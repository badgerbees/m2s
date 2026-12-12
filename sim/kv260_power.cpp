// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

#include "Vm2s_kv260_top.h"
#include "verilated_saif_c.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("expected half-period in ps, boot word count, and SAIF destination");
    const auto half = std::stoull(argv[1]);
    const auto boot_words = std::stoull(argv[2]);
    if (half != 2000 && half != 2500 && half != 3334 && half != 4000 && half != 4546)
        throw std::runtime_error("unsupported clock period");
    VerilatedContext context;
    context.traceEverOn(true);
    Vm2s_kv260_top dut{&context};
    VerilatedSaifC trace;
    dut.trace(&trace, 4);
    bool recording = false;
    auto tick = [&] {
        if (recording) context.timeInc(half);
        dut.clk = 1;
        dut.eval();
        if (recording) trace.dump(context.time());
        if (recording) context.timeInc(half);
        dut.clk = 0;
        dut.eval();
        if (recording) trace.dump(context.time());
    };
    dut.clk = 0;
    dut.rst_n = 0;
    dut.s_axis_tdata = 0;
    dut.s_axis_tvalid = 0;
    dut.s_axis_tuser = 0;
    dut.m_axis_tready = 0;
    dut.eval();
    tick();
    dut.rst_n = 1;
    std::ifstream boot("kv260_boot.mem");
    for (std::uint64_t i = 0; i < boot_words; ++i) {
        unsigned word;
        if (!(boot >> std::hex >> word) || word > 65535) throw std::runtime_error("invalid AXI boot image");
        dut.s_axis_tdata = word;
        dut.s_axis_tvalid = 1;
        dut.eval();
        if (!dut.s_axis_tready || dut.m_axis_tvalid) throw std::runtime_error("AXI boot word refused");
        tick();
    }
    dut.s_axis_tvalid = 0;
    dut.m_axis_tready = 1;
    dut.eval();
    tick();

    std::ifstream stimulus("power_stimulus.txt");
    int frames, prefix;
    if (!(stimulus >> frames >> prefix) || prefix < 1 || frames < prefix)
        throw std::runtime_error("invalid power stimulus");
    unsigned previous = 0;
    int captured = 0;
    for (int frame = 0; frame < frames; ++frame) {
        unsigned token, expected;
        if (!(stimulus >> token >> expected)) throw std::runtime_error("short power stimulus");
        dut.s_axis_tdata = frame < prefix ? token : previous;
        dut.s_axis_tuser = frame == 0;
        dut.s_axis_tvalid = 1;
        dut.eval();
        if (!dut.s_axis_tready || dut.s_axis_tdata != token)
            throw std::runtime_error("AXI input refused or diverged from greedy decode");
        if (frame == prefix - 1) {
            trace.open(argv[3]);
            trace.dump(0);
            recording = true;
        }
        tick();
        dut.s_axis_tuser = 0;
        dut.s_axis_tvalid = 0;
        for (int wait = 0; !dut.m_axis_tvalid && wait < 2000000; ++wait) tick();
        if (!dut.m_axis_tvalid || !dut.m_axis_tlast || dut.m_axis_tdata != expected)
            throw std::runtime_error("AXI power replay differs from the reference");
        previous = dut.m_axis_tdata;
        tick();
        if (recording) ++captured;
    }
    trace.close();
    dut.final();
    std::cout << "PASS " << captured << " captured decode replies\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
