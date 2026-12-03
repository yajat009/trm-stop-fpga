# Local C simulation with clang/g++ and the Vitis ap_int headers.
# make test       -> generate golden vectors and run bit-exact unit tests
# make headers    -> copy ap_int headers from balboa into third_party/
CXX      ?= clang++
VITIS_INC ?= third_party/vitis_include
CXXFLAGS ?= -std=c++14 -O2 -Wall -Wno-unknown-pragmas -Wno-unused-label -Wno-unknown-warning-option
INC      := -I$(VITIS_INC) -Ihls/include -Ihls/src -Ihls/tb
BUILD    := build
VEC      := $(BUILD)/vectors

# Multi-slot engine (novelty P2): NS slots, fast random-weight case.
# PP > 1: PP positions/channels per slot share each weight fetch (novelty N4).
NS ?= 2
PP ?= 1
test-multi:
	python3 -W ignore experiments/novelty/make_multi_tb.py --case fast --ns $(NS) --out $(BUILD)/multi_fast$(NS)
	$(CXX) $(CXXFLAGS) $(INC) -DTRM_NS=$(NS) -DTRM_PP=$(PP) hls/tb/tb_multi.cpp hls/src/trm_multi.cpp -o $(BUILD)/tb_multi$(NS)_pp$(PP)
	$(BUILD)/tb_multi$(NS)_pp$(PP) $(BUILD)/multi_fast$(NS)

.PHONY: test-multi test test-model vectors model headers clean
test: $(BUILD)/tb_units vectors
	$(BUILD)/tb_units $(VEC)

# Full network: 2 puzzles, 2 rounds of T=1, n=1 (the full 16x3x6 loop is too slow for C-sim).
MODEL_ARGS ?= --puzzles 2 --rounds 2 --t 1 --n 1
test-model: $(BUILD)/tb_model model
	$(BUILD)/tb_model $(BUILD)/model

model:
	python3 -W ignore golden/run_model.py $(MODEL_ARGS) --out $(BUILD)/model

$(BUILD)/tb_model: hls/tb/tb_model.cpp hls/src/*.cpp hls/src/*.h hls/include/*.h hls/tb/*.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) hls/tb/tb_model.cpp hls/src/trm_model.cpp -o $@

vectors:
	python3 golden/gen_vectors.py $(VEC)

$(BUILD)/tb_units: hls/tb/tb_units.cpp hls/src/*.cpp hls/src/*.h hls/include/*.h hls/tb/*.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) hls/tb/tb_units.cpp hls/src/units_top.cpp -o $@

headers:
	mkdir -p $(VITIS_INC)
	ssh balboa 'cd /ecelib/eceware/xilinx_2023.1/Vitis_HLS/2023.1/include && tar cf - .' | tar xf - -C $(VITIS_INC)
	scripts/patch_headers_for_clang.sh $(VITIS_INC)

clean:
	rm -rf $(BUILD)
