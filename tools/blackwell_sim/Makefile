# Standalone build for the Blackwell preemption latency simulator.
# No CUDA dependency — pure C++17 discrete-event simulation.

CXX      ?= c++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

sim: sim.cpp
	$(CXX) $(CXXFLAGS) sim.cpp -o sim

run: sim
	./sim 50000 42 | tee results/sim_output.txt

clean:
	rm -f sim

.PHONY: run clean
