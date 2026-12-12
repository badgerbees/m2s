// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

#include "Vm2s_core.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif

#include <algorithm>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

struct TestVector {
    std::vector<int> input;
    std::vector<int> output;
};

template <class Port>
void set_lane(Port& port, int lane, int value) {
    const uint64_t bits = static_cast<unsigned>(value) & 0xf;
    if constexpr (std::is_integral_v<Port>) {
        const int offset = 4 * lane;
        port = (static_cast<uint64_t>(port) & ~(uint64_t{0xf} << offset)) | (bits << offset);
    } else {
        const int offset = 4 * (lane % 8);
        uint32_t& word = port[lane / 8];
        word = (word & ~(uint32_t{0xf} << offset)) | (bits << offset);
    }
}

template <class Port>
int signed_lane(const Port& port, int lane) {
    uint64_t bits;
    if constexpr (std::is_integral_v<Port>) {
        bits = static_cast<uint64_t>(port) >> (4 * lane);
    } else {
        bits = port[lane / 8] >> (4 * (lane % 8));
    }
    const int nibble = bits & 0xf;
    return nibble >= 8 ? nibble - 16 : nibble;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: Vm2s_core <vectors.txt> [waveform.vcd]\n";
        return 2;
    }

    try {
        std::ifstream stream(argv[1]);
        int inputs, outputs, latency, interval, count;
        if (!(stream >> inputs >> outputs >> latency >> interval >> count) ||
            inputs <= 0 || outputs <= 0 || latency < 1 || interval < 1 || count <= 0) {
            throw std::runtime_error("Invalid vector header");
        }
        std::vector<TestVector> vectors(count);
        for (auto& vector : vectors) {
            vector.input.resize(inputs);
            vector.output.resize(outputs);
            for (int& value : vector.input) stream >> value;
            for (int& value : vector.output) stream >> value;
        }
        if (!stream) throw std::runtime_error("Incomplete vector data");

        Vm2s_core dut;
#if VM_TRACE
        VerilatedVcdC trace;
        uint64_t time = 0;
        if (argc == 3) {
            Verilated::traceEverOn(true);
            dut.trace(&trace, 99);
        }
#endif
        auto tick = [&] {
            dut.clk = 0;
            dut.eval();
#if VM_TRACE
            if (trace.isOpen()) trace.dump(time++);
#endif
            dut.clk = 1;
            dut.eval();
#if VM_TRACE
            if (trace.isOpen()) trace.dump(time++);
#endif
        };
        auto drive = [&](const TestVector& vector) {
            for (int lane = 0; lane < inputs; ++lane) {
                set_lane(dut.in_data, lane, vector.input[lane]);
            }
        };

        // Reset once at startup and again with an inference in flight.
        dut.rst = 1;
        dut.in_valid = 0;
        tick();
        if (dut.out_valid) throw std::runtime_error("Reset left out_valid asserted");
        dut.rst = 0;
        dut.in_valid = 1;
        drive(vectors.front());
        tick();
        if (dut.out_valid) throw std::runtime_error("Output arrived before pipeline latency");
        dut.rst = 1;
        dut.in_valid = 0;
        tick();
        dut.rst = 0;
        for (int i = 0; i <= latency; ++i) {
            tick();
            if (dut.out_valid) throw std::runtime_error("Reset did not flush the pipeline");
        }

        std::deque<int> pending(latency, -1);
#ifdef M2S_ACTION_DELAY
        constexpr int action_delay = M2S_ACTION_DELAY;
        std::deque<int> pending_actions(action_delay, -1);
        int checked_actions = 0;
#else
        constexpr int action_delay = 0;
#endif
#if VM_TRACE
        if (argc == 3) trace.open(argv[2]);
#endif
        int next = 0;
        int checked = 0;
        int last_input = -interval;
        // Use a common trace window for variants with unequal pipeline delays.
        const int drain = (argc == 3 && latency < 62 ? 64 : latency + 2) + action_delay;
        for (int cycle = 0; next < count || cycle <= last_input + drain; ++cycle) {
            // Drive at full rate between bubbles to check both throughput and valid alignment.
            dut.in_valid = next < count && cycle - last_input >= interval &&
                           cycle % (17 * interval + 1) >= interval;
            if (dut.in_valid) {
                drive(vectors[next]);
                pending.push_back(next++);
                last_input = cycle;
            } else {
                pending.push_back(-1);
            }
            const int expected = pending.front();
            pending.pop_front();
            tick();
            if (bool(dut.out_valid) != (expected >= 0)) {
                std::cerr << "Cycle " << cycle << ": out_valid mismatch\n";
                return 1;
            }
#ifdef M2S_ACTION_DELAY
            pending_actions.push_back(expected);
            const int action = pending_actions.front();
            pending_actions.pop_front();
            if (bool(dut.action_valid) != (action >= 0))
                throw std::runtime_error("Action valid mismatch");
            if (action >= 0) {
                const auto& logits = vectors[action].output;
                const auto winner = std::max_element(logits.begin(), logits.end()) - logits.begin();
                if (dut.action_id != winner) throw std::runtime_error("Action ID mismatch");
                ++checked_actions;
            }
#endif
            if (expected < 0) continue;
            for (int lane = 0; lane < outputs; ++lane) {
                const int actual = signed_lane(dut.out_data, lane);
                const int golden = vectors[expected].output[lane];
                if (actual != golden) {
                    std::cerr << "Vector " << expected << ", output " << lane
                              << ": expected " << golden << ", got " << actual << '\n';
                    return 1;
                }
            }
            ++checked;
        }
        dut.final();
#if VM_TRACE
        if (trace.isOpen()) trace.close();
#endif
        if (checked != count) throw std::runtime_error("Some vectors were never checked");
#ifdef M2S_ACTION_DELAY
        if (checked_actions != count) throw std::runtime_error("Some action IDs were never checked");
        std::cout << "PASS: " << checked_actions << " bit-exact action IDs\n";
#endif
        std::cout << "PASS: " << checked << "/" << count << " bit-exact vectors ("
                  << checked * outputs << " outputs), latency " << latency << " cycles\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
