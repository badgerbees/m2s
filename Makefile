# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

.DEFAULT_GOAL := baseline
PYTHON ?= python3

ifneq ($(wildcard tools/oss-cad-suite/bin/yosys),)
export PATH := $(abspath tools/oss-cad-suite/bin):$(PATH)
endif

.PHONY: baseline benchmark check-tools model rtl rtl-opt sim sim-opt synth synth-gowin
baseline: check-tools
	$(MAKE) model
	$(MAKE) sim
	$(MAKE) synth

check-tools:
	yosys -V
	nextpnr-ecp5 --version
	verilator --version

.PHONY: baseline-cpu
baseline-cpu:
	$(PYTHON) -m scripts.baseline_cpu

model:
	$(PYTHON) model/train_export.py

rtl: build/m2s_core.sv build/rtl.json

build/m2s_core.sv build/rtl.json &: model/weights.json rtl_gen/gen_baseline.py
	$(PYTHON) rtl_gen/gen_baseline.py

sim: rtl
	$(PYTHON) sim/run.py

synth: rtl
	$(PYTHON) synth/run.py

rtl-opt: build/opt/m2s_core.sv build/opt/rtl.json

build/opt/m2s_core.sv build/opt/rtl.json &: model/weights.json rtl_gen/gen_baseline.py rtl_gen/gen_opt.py
	$(PYTHON) rtl_gen/gen_opt.py

sim-opt: rtl-opt
	$(PYTHON) sim/run.py build/opt

synth-gowin: rtl
	$(PYTHON) synth/run.py --target gowin

benchmark: sim sim-opt
	$(MAKE) synth
	$(MAKE) synth-gowin
	$(PYTHON) synth/run.py --variant opt
	$(PYTHON) synth/run.py --target gowin --variant opt
	$(PYTHON) synth/run.py --compare

.PHONY: robotics-policy robotics
ROBOTICS_WEIGHTS := model/robotics/weights.json
ROBOTICS_VECTORS := model/robotics/golden_trajectory.json
ROBOTICS_BUILD := build/robotics

robotics-policy:
	$(PYTHON) model/train_robotics_policy.py

robotics:
	$(PYTHON) rtl_gen/gen_baseline.py --weights $(ROBOTICS_WEIGHTS) --output $(ROBOTICS_BUILD)/baseline
	$(PYTHON) rtl_gen/gen_opt.py --weights $(ROBOTICS_WEIGHTS) --output $(ROBOTICS_BUILD)/v1
	$(PYTHON) rtl_gen/gen_opt.py --weights $(ROBOTICS_WEIGHTS) --bit-planes-per-cycle 2 --output $(ROBOTICS_BUILD)/v2-ungated
	$(PYTHON) rtl_gen/gen_opt.py --weights $(ROBOTICS_WEIGHTS) --bit-planes-per-cycle 2 --delta-gating --output $(ROBOTICS_BUILD)/v2
	$(PYTHON) sim/run.py $(ROBOTICS_BUILD)/baseline --vectors $(ROBOTICS_VECTORS)
	$(PYTHON) sim/run.py $(ROBOTICS_BUILD)/v1 --vectors $(ROBOTICS_VECTORS)
	$(PYTHON) sim/run.py $(ROBOTICS_BUILD)/v2-ungated --vectors $(ROBOTICS_VECTORS) --trace
	$(PYTHON) sim/run.py $(ROBOTICS_BUILD)/v2 --vectors $(ROBOTICS_VECTORS) --trace
	$(PYTHON) sim/toggles.py $(ROBOTICS_BUILD)/v2-ungated/trajectory.vcd $(ROBOTICS_BUILD)/v2/trajectory.vcd --output $(ROBOTICS_BUILD)/toggles.json
	for target in ecp5 gowin; do \
		$(PYTHON) synth/run.py --target $$target --variant baseline --source $(ROBOTICS_BUILD)/baseline --results $(ROBOTICS_BUILD)/results/$$target/baseline && \
		$(PYTHON) synth/run.py --target $$target --variant opt --source $(ROBOTICS_BUILD)/v1 --results $(ROBOTICS_BUILD)/results/$$target/v1 && \
		$(PYTHON) synth/run.py --target $$target --variant opt --source $(ROBOTICS_BUILD)/v2 --results $(ROBOTICS_BUILD)/results/$$target/v2 --freq 150 || exit $$?; \
	done
	$(PYTHON) synth/robotics_report.py

.PHONY: ce-sweep verify-hw bitstream
UART_BAUD ?= 921600
PWM ?= 0
HW_FLAGS := --baud $(UART_BAUD) $(if $(filter 1,$(PWM)),--pwm)
CE_BUILD := build/hw/ce
DEPLOY_CORE := $(CE_BUILD)/tau0

$(DEPLOY_CORE)/m2s_core.sv $(DEPLOY_CORE)/rtl.json &: $(ROBOTICS_WEIGHTS) rtl_gen/gen_opt.py rtl_gen/gen_baseline.py
	$(PYTHON) rtl_gen/gen_opt.py --weights $(ROBOTICS_WEIGHTS) --bit-planes-per-cycle 2 --delta-gating --ce-gating --output $(DEPLOY_CORE)

ce-sweep:
	$(PYTHON) model/eval_deadband.py
	$(PYTHON) rtl_gen/gen_opt.py --weights $(ROBOTICS_WEIGHTS) --bit-planes-per-cycle 2 --output $(CE_BUILD)/ungated
	$(PYTHON) sim/run.py $(CE_BUILD)/ungated --vectors $(CE_BUILD)/trajectory_tau0.json --trace
	set -e; for tau in 0 1; do \
		$(PYTHON) rtl_gen/gen_opt.py --weights $(ROBOTICS_WEIGHTS) --bit-planes-per-cycle 2 --delta-gating --tau $$tau --output $(CE_BUILD)/data$$tau; \
		$(PYTHON) rtl_gen/gen_opt.py --weights $(ROBOTICS_WEIGHTS) --bit-planes-per-cycle 2 --delta-gating --ce-gating --tau $$tau --output $(CE_BUILD)/tau$$tau; \
		$(PYTHON) sim/run.py $(CE_BUILD)/data$$tau --vectors $(CE_BUILD)/trajectory_tau$$tau.json --trace; \
		$(PYTHON) sim/run.py $(CE_BUILD)/tau$$tau --vectors $(CE_BUILD)/trajectory_tau$$tau.json --trace; \
		$(PYTHON) sim/toggles.py $(CE_BUILD)/data$$tau/trajectory.vcd $(CE_BUILD)/tau$$tau/trajectory.vcd --output $(CE_BUILD)/ce_tau$$tau.json; \
		$(PYTHON) sim/toggles.py $(CE_BUILD)/ungated/trajectory.vcd $(CE_BUILD)/tau$$tau/trajectory.vcd --output $(CE_BUILD)/combined_tau$$tau.json; \
	done

verify-hw: $(DEPLOY_CORE)/m2s_core.sv $(DEPLOY_CORE)/rtl.json
	$(PYTHON) sim/run_uart.py $(HW_FLAGS)

bitstream: verify-hw
	$(PYTHON) synth/bitstream.py all $(HW_FLAGS)

.PHONY: verify-nano20k bitstream-nano20k
NANO_CORE := $(CE_BUILD)/tau1

$(NANO_CORE)/m2s_core.sv $(NANO_CORE)/rtl.json &: $(ROBOTICS_WEIGHTS) rtl_gen/gen_opt.py rtl_gen/gen_baseline.py
	$(PYTHON) rtl_gen/gen_opt.py --weights $(ROBOTICS_WEIGHTS) --bit-planes-per-cycle 2 --delta-gating --ce-gating --tau 1 --output $(NANO_CORE)

verify-nano20k: $(NANO_CORE)/m2s_core.sv $(NANO_CORE)/rtl.json
	$(PYTHON) sim/run_uart.py --board nano20k $(HW_FLAGS)

bitstream-nano20k: verify-nano20k
	$(PYTHON) synth/bitstream.py all --board nano20k $(HW_FLAGS)

.PHONY: tiny-lm
TINY_LM := examples/tiny_lm
TILED_BUILD := build/tiny_lm/core

tiny-lm:
	$(PYTHON) -m m2s compile --mode tiled --target tangnano20k --weights $(TINY_LM)/weights.json --output $(TILED_BUILD)
	$(PYTHON) -m m2s verify --mode tiled --weights $(TINY_LM)/weights.json --trajectory $(TINY_LM)/trajectory.json --output $(TILED_BUILD)
	$(PYTHON) -m synth.tiled_board --build $(TILED_BUILD)

.PHONY: hybrid-lm
HYBRID_BUILD := build/hybrid_lm/core
HYBRID_TAU ?= 0

hybrid-lm: tiny-lm
	$(PYTHON) -m m2s verify --mode hybrid --tau $(HYBRID_TAU) --weights $(TINY_LM)/weights.json --trajectory $(TINY_LM)/trajectory.json --output $(HYBRID_BUILD)
	$(PYTHON) -m synth.tiled_board --build $(HYBRID_BUILD)
	$(PYTHON) -m synth.hybrid_report

.PHONY: tiny-transformer
TRANSFORMER := examples/tiny_transformer

tiny-transformer:
	set -e; for mode in tiled hybrid; do \
	  $(PYTHON) -m m2s verify --mode $$mode --weights $(TRANSFORMER)/weights.json --trajectory $(TRANSFORMER)/trajectory.json --output build/tiny_transformer/$$mode; \
	  $(PYTHON) -m synth.transformer_board $$mode; \
	done
	$(PYTHON) -m synth.transformer_board report

.PHONY: kv260-benchmark kv260-sweep kv260-character-benchmark kv260-tiled kv260-hybrid kv260-train kv260-train-character
.PHONY: kv260-bpe-codegen kv260-bpe-verify kv260-bpe-map kv260-shared kv260-train-shared
.PHONY: task-quality edge-commands kv260-vivado
KV260 := examples/kv260_transformer
KV260_BPE := $(KV260)/bpe
KV260_BPE_BUILD := build/kv260_transformer/bpe
KV260_SHARED_BUILD := build/kv260_transformer/shared_5m

kv260-train:
	$(PYTHON) $(KV260)/train_bpe.py

kv260-train-shared:
	$(PYTHON) $(KV260)/train_bpe.py --profile shared_5m

kv260-train-character:
	$(PYTHON) $(KV260)/train_export.py

ifeq ($(KV260_PROFILE),shared_5m)
kv260-benchmark:
	$(PYTHON) -m synth.kv260 shared-5m --mode hybrid $(if $(KV260_LANES),--lanes $(KV260_LANES))
else
kv260-benchmark: kv260-bpe-verify kv260-bpe-map
	$(PYTHON) -m synth.kv260 bpe-report
	$(MAKE) kv260-shared
endif

kv260-shared:
	$(PYTHON) -m synth.kv260 shared-5m

kv260-sweep: kv260-shared
	$(PYTHON) -m scripts.kv260_workload_sweep

kv260-vivado:
	$(PYTHON) -m scripts.run_kv260_vivado $(if $(KV260_PROFILE),--profile $(KV260_PROFILE)) $(if $(KV260_CLOCK_MHZ),--clock-mhz $(KV260_CLOCK_MHZ))

ifneq ($(words $(wildcard $(KV260_SHARED_BUILD)/hybrid-2048/resources.json $(KV260_SHARED_BUILD)/tiled/resources.json)),2)
task-quality: kv260-shared
endif
task-quality:
	$(PYTHON) -m scripts.eval_task_quality
	$(PYTHON) -m synth.kv260 shared-5m-report

edge-commands:
	$(PYTHON) -m scripts.eval_edge_commands

kv260-bpe-codegen:
	$(PYTHON) -m m2s compile --target kv260 --mode hybrid --weights $(KV260_BPE)/weights.json

kv260-bpe-verify: kv260-bpe-codegen
	$(PYTHON) -m sim.kv260 $(KV260_BPE_BUILD) $(KV260_BPE)/trajectory.json.gz
	$(PYTHON) -m sim.kv260 $(KV260_BPE_BUILD) $(KV260_BPE)/trajectory.json.gz --trace-limit 16

kv260-bpe-map: kv260-bpe-codegen
	$(PYTHON) -m synth.kv260 bpe

kv260-character-benchmark: kv260-tiled kv260-hybrid
	$(PYTHON) -m synth.kv260 report

kv260-tiled kv260-hybrid: kv260-%:
	$(PYTHON) -m m2s verify --target kv260 --mode $* --weights $(KV260)/weights.json --trajectory $(KV260)/trajectory.json
	$(PYTHON) -m synth.kv260 $*
