# Local C simulation with clang/g++ and the Vitis ap_int headers.
# make test       -> generate golden vectors and run bit-exact unit tests
# make headers    -> copy ap_int headers from balboa into third_party/
CXX      ?= clang++
VITIS_INC ?= third_party/vitis_include
CXXFLAGS ?= -std=c++14 -O2 -Wall -Wno-unknown-pragmas -Wno-unused-label -Wno-unknown-warning-option
INC      := -I$(VITIS_INC) -Ihls/include -Ihls/src -Ihls/tb
BUILD    := build
VEC      := $(BUILD)/vectors

.PHONY: test vectors headers clean
test: $(BUILD)/tb_units vectors
	$(BUILD)/tb_units $(VEC)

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
