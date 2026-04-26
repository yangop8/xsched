// Blackwell Level-1/2/3 preemption latency simulator.
//
// Models a low-priority (LP) CUDA stream that has saturated the SMs and a
// high-priority (HP) request that arrives at a uniformly-random instant. We
// measure the time from HP arrival until HP gets its first SM to start
// executing, under three preemption policies:
//
//   L1 (block):    drain the LP stream — HP waits for ALL queued LP work +
//                  the currently-running LP kernel to finish naturally.
//   L2 (deactivate, wait-value gate):
//                  stop launching MORE LP kernels but the in-flight one
//                  finishes naturally. HP starts when the in-flight kernel
//                  ends.
//   L3 (interrupt, cooperative kill):
//                  flip the kill flag. The in-flight cooperating kernel exits
//                  at its next checkpoint (typically D_lp / N_chk apart). HP
//                  starts after kill_setup + (interval/2) on average.
//
// Build:   c++ -O2 -std=c++17 sim.cpp -o sim
// Run:     ./sim [N_TRIALS] [SEED]
//
// Outputs a CSV table (one row per policy) and a human-readable summary.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

// All time units are microseconds.
struct Workload {
    int    queue_depth;      // # of LP kernels already enqueued in the stream
    double D_lp;             // mean LP kernel duration (µs)
    double cv_lp;            // coefficient of variation for LP duration
    double chk_interval;     // L3: avg checkpoint period inside an LP kernel
    double l2_setup;         // L2 control overhead (gate-write + ctrl sync)
    double l3_setup;         // L3 control overhead (kill-write + ctrl sync)
};

struct Stats {
    double mean;
    double p50;
    double p90;
    double p99;
    double max;
};

Stats Summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    Stats s{};
    if (v.empty()) return s;
    double sum = 0;
    for (double x : v) sum += x;
    s.mean = sum / v.size();
    auto pct = [&](double p) { return v[std::min<size_t>(v.size() - 1,
                                       size_t(p * v.size()))]; };
    s.p50 = pct(0.50);
    s.p90 = pct(0.90);
    s.p99 = pct(0.99);
    s.max = v.back();
    return s;
}

// Sample LP kernel durations from a log-normal of given mean & CV.
double LogNormal(std::mt19937 &rng, double mean, double cv) {
    if (cv <= 0) return mean;
    double sigma2 = std::log(1.0 + cv * cv);
    double mu     = std::log(mean) - 0.5 * sigma2;
    std::normal_distribution<double> n(mu, std::sqrt(sigma2));
    return std::exp(n(rng));
}

// Run one HP-arrival trial under each policy. Returns the HP wait time.
struct TrialOut {
    double t_l1;
    double t_l2;
    double t_l3;
};

TrialOut OneTrial(const Workload &w, std::mt19937 &rng) {
    // Build the LP kernel queue: durations.
    std::vector<double> durs(w.queue_depth);
    for (auto &d : durs) d = LogNormal(rng, w.D_lp, w.cv_lp);

    // Pick which kernel is currently running and how far along it is.
    // We treat the stream as if it has been running for a long time, so HP
    // arrives uniformly inside the *currently-running* kernel.
    std::uniform_int_distribution<int> kpick(0, w.queue_depth - 1);
    int    cur_idx     = kpick(rng);
    double cur_dur     = durs[cur_idx];
    std::uniform_real_distribution<double> upos(0.0, 1.0);
    double cur_elapsed = upos(rng) * cur_dur;
    double cur_remain  = cur_dur - cur_elapsed;

    // L1: drain everything from cur_idx (the rest of the current kernel) plus
    //     all queued kernels that come after it.
    double t_l1 = cur_remain;
    for (int i = cur_idx + 1; i < w.queue_depth; ++i) t_l1 += durs[i];

    // L2: only the in-flight kernel keeps running, then HP gets the SMs.
    double t_l2 = w.l2_setup + cur_remain;

    // L3: in-flight cooperating kernel exits at next checkpoint. The phase
    //     into the current checkpoint window is uniform on [0, chk_interval),
    //     so the wait until the next checkpoint averages chk_interval/2.
    //     Bound it by cur_remain (a kernel close to natural completion may
    //     finish before the next checkpoint).
    std::uniform_real_distribution<double> uchk(0.0, w.chk_interval);
    double until_checkpoint = uchk(rng);
    double t_l3 = w.l3_setup + std::min(until_checkpoint, cur_remain);

    return {t_l1, t_l2, t_l3};
}

void RunScenario(const std::string &label, const Workload &w, int n_trials,
                 std::mt19937 &rng) {
    std::vector<double> v_l1, v_l2, v_l3;
    v_l1.reserve(n_trials); v_l2.reserve(n_trials); v_l3.reserve(n_trials);
    for (int i = 0; i < n_trials; ++i) {
        TrialOut t = OneTrial(w, rng);
        v_l1.push_back(t.t_l1);
        v_l2.push_back(t.t_l2);
        v_l3.push_back(t.t_l3);
    }
    Stats s1 = Summarize(v_l1);
    Stats s2 = Summarize(v_l2);
    Stats s3 = Summarize(v_l3);

    std::printf("\n=== Scenario: %s ===\n", label.c_str());
    std::printf("  queue_depth=%d  D_lp=%.1fus  cv_lp=%.2f  "
                "chk_interval=%.1fus  l2_setup=%.1fus  l3_setup=%.1fus\n",
                w.queue_depth, w.D_lp, w.cv_lp, w.chk_interval,
                w.l2_setup, w.l3_setup);
    std::printf("%-6s %12s %12s %12s %12s %12s\n",
                "policy", "mean(us)", "p50(us)", "p90(us)", "p99(us)", "max(us)");
    auto row = [&](const char *name, const Stats &s) {
        std::printf("%-6s %12.2f %12.2f %12.2f %12.2f %12.2f\n",
                    name, s.mean, s.p50, s.p90, s.p99, s.max);
    };
    row("L1", s1); row("L2", s2); row("L3", s3);

    std::printf("  speedup (L2 over L1, mean) : %6.2fx\n", s1.mean / s2.mean);
    std::printf("  speedup (L3 over L1, mean) : %6.2fx\n", s1.mean / s3.mean);
    std::printf("  speedup (L3 over L2, mean) : %6.2fx\n", s2.mean / s3.mean);
    std::printf("  speedup (L3 over L1, p99)  : %6.2fx\n", s1.p99 / s3.p99);

    // CSV row for downstream parsing.
    std::printf("CSV,%s,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                label.c_str(), w.queue_depth,
                s1.mean, s2.mean, s3.mean,
                s1.p50, s2.p50, s3.p50,
                s1.p99, s2.p99, s3.p99,
                w.D_lp);
}

} // namespace

int main(int argc, char **argv) {
    int      n_trials = (argc > 1) ? std::atoi(argv[1]) : 50000;
    uint64_t seed     = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 42;
    std::mt19937 rng(seed);

    std::printf("Blackwell L1/L2/L3 preemption HP-latency simulator\n");
    std::printf("trials=%d  seed=%llu\n", n_trials,
                (unsigned long long)seed);
    std::printf("CSV header: tag,scenario,Q,L1mean,L2mean,L3mean,L1p50,L2p50,"
                "L3p50,L1p99,L2p99,L3p99,D_lp_us\n");

    // Realistic scenarios. Numbers are calibrated for Blackwell-class GPUs:
    //   - Stream queue depth typical for inference servers: 8-128.
    //   - D_lp ranges from short (decoder layer ~50us) to long (large GEMM/conv ~5ms).
    //   - chk_interval is what a cooperating LP kernel can poll the kill flag at;
    //     set to ~1% of kernel duration for tile-loop-style kernels.
    //   - l2_setup ~3us : one cuStreamWriteValue32 + ctrl sync.
    //   - l3_setup ~5us : adds the kill-flag write + ctrl sync.
    Workload scenarios[] = {
        // label                        Q,    D_lp,  cv,  chk, l2,  l3
        {  /*serving small batch*/      32,   50.0,  0.5, 0.5,  3.0, 5.0 },
        {  /*serving medium batch*/     32,  500.0,  0.5, 5.0,  3.0, 5.0 },
        {  /*training step (deep Q)*/  128, 2000.0,  0.4, 20.0, 3.0, 5.0 },
        {  /*video conf foreground*/    16,  100.0,  0.7, 1.0,  3.0, 5.0 },
        {  /*long-tail GEMM*/           64, 5000.0,  0.3, 50.0, 3.0, 5.0 },
        {  /*shallow queue*/             4,  500.0,  0.5, 5.0,  3.0, 5.0 },
        {  /*persistent kernel*/         1,10000.0,  0.0, 5.0,  3.0, 5.0 },
    };
    const char *labels[] = {
        "serving-small",
        "serving-medium",
        "training-deepQ",
        "videoconf-fg",
        "long-tail-GEMM",
        "shallow-queue",
        "persistent-kernel",
    };
    constexpr int N = sizeof(scenarios) / sizeof(scenarios[0]);
    for (int i = 0; i < N; ++i) RunScenario(labels[i], scenarios[i], n_trials, rng);

    return 0;
}
