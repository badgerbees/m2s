// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

#ifdef TANG_NANO_20K
#include "Vm2s_nano20k_top.h"
using Board = Vm2s_nano20k_top;
#else
#include "Vm2s_primer20k_top.h"
using Board = Vm2s_primer20k_top;
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

class SerialBench {
public:
    explicit SerialBench(int baud) : bit_cycles(135000000.0 / baud) {}

    void reset(bool asserted) {
#ifdef TANG_NANO_20K
        dut.btn_s1 = asserted;
#else
        dut.rst_n = !asserted;
#endif
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
        ++now;
#ifdef TANG_NANO_PROBES
        if (dut.probe_start) launched = now;
        if (dut.probe_valid) {
            probe_cycles = now - launched;
            ++probe_count;
        }
#endif
        if (receive_bit < 0) {
            if (!dut.uart_tx) {
                receive_bit = 0;
                incoming = 0;
                sample_at = now + 1.5 * bit_cycles;
            }
        } else if (now >= sample_at) {
            if (receive_bit == 8) {
                if (!dut.uart_tx) throw std::runtime_error("Invalid reply stop bit");
                received.push_back(incoming);
                receive_bit = -1;
            } else {
                incoming |= dut.uart_tx << receive_bit++;
                sample_at += bit_cycles;
            }
        }
    }

    void idle(unsigned cycles) {
        dut.uart_rx = 1;
        for (unsigned i = 0; i < cycles; ++i) tick();
    }

    void write_byte(uint8_t byte) {
        const double start = now;
        const unsigned bits = (1u << 9) | (unsigned(byte) << 1);
        for (unsigned i = 0; i < 10; ++i) {
            dut.uart_rx = (bits >> i) & 1;
            const double end = start + (i + 1) * bit_cycles;
            while (now < end) tick();
        }
    }

    void read_reply() {
        const double deadline = now + 260 * bit_cycles;
        while (received.size() < 24 && now < deadline) tick();
        if (received.size() != 24) throw std::runtime_error("Reply timed out");
    }

    Board dut;
    std::vector<uint8_t> received;
#ifdef TANG_NANO_PROBES
    uint64_t probe_cycles = 0;
    int probe_count = 0;
#endif

private:
    const double bit_cycles;
    uint64_t now = 0;
#ifdef TANG_NANO_PROBES
    uint64_t launched = 0;
#endif
    double sample_at = 0;
    int receive_bit = -1;
    uint8_t incoming = 0;
};

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    try {
        const int baud = std::stoi(argv[2]);
        const int expected_cycles = std::stoi(argv[3]);
        const int frames = std::stoi(argv[4]);
        std::ifstream vectors(argv[1], std::ios::binary);
        SerialBench bench(baud);
        bench.reset(true);
        bench.idle(32);
        bench.reset(false);
        bench.idle(32);
        if ((bench.dut.led & 4) || !bench.dut.uart_tx)
            throw std::runtime_error("PLL lock or UART idle status missing");

        // A truncated request must expire without triggering inference.
        bench.write_byte(0x7c);
        bench.write_byte(0x00);
        bench.idle(620000);
        if (!bench.received.empty()) throw std::runtime_error("Incomplete frame produced a reply");
        uint32_t prior_timestamp = 0;
        for (int frame = 0; frame < frames; ++frame) {
            std::array<uint8_t, 48> data{};
            if (!vectors.read(reinterpret_cast<char*>(data.data()), data.size()))
                throw std::runtime_error("Truncated test vectors");
            bench.received.clear();
            for (unsigned i = 0; i < 32; ++i) bench.write_byte(data[i]);
            bench.read_reply();
            const auto& reply = bench.received;
            if (reply[0] != 'I' || reply[1] != '1' ||
                !std::equal(data.begin() + 32, data.end(), reply.begin() + 2))
                throw std::runtime_error("Bit-exact UART mismatch on frame " + std::to_string(frame));
            const int cycles = reply[22] | (reply[23] << 8);
            if (cycles != expected_cycles)
                throw std::runtime_error("Expected " + std::to_string(expected_cycles) +
                                         " cycles, got " + std::to_string(cycles));
            uint32_t timestamp = 0;
            for (unsigned i = 0; i < 4; ++i) timestamp |= uint32_t(reply[18+i]) << (8*i);
            if (frame && timestamp <= prior_timestamp)
                throw std::runtime_error("Inference timestamps did not increase");
            prior_timestamp = timestamp;
            if (bench.dut.led & 2) throw std::runtime_error("Inference LED did not pulse");
#ifdef TANG_NANO_20K
            if (bench.dut.led & 16) throw std::runtime_error("UART RX LED did not pulse");
            int action_score[2] = {};
            for (int lane = 0; lane < 32; ++lane) {
                const int nibble = (data[32 + lane / 2] >> (4 * (lane % 2))) & 15;
                action_score[lane / 16] += nibble >= 8 ? nibble - 16 : nibble;
            }
            const bool action = action_score[1] > action_score[0];
            if ((!(bench.dut.led & 32)) != action)
                throw std::runtime_error("Policy action LED mismatch on frame " + std::to_string(frame));
#endif
#ifdef TANG_NANO_PROBES
            if (bench.probe_count != frame + 1 || bench.probe_cycles != unsigned(expected_cycles))
                throw std::runtime_error("Probe pulse count or latency mismatch");
#endif
        }
        bench.dut.final();
        std::cout << "PASS: " << frames << " UART frames at " << baud
                  << " baud, " << expected_cycles << " core cycles each\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
