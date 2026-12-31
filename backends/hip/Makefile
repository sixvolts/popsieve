HIPCC ?= hipcc
ARCH  ?= gfx1030
ROOT  := ../..
BUILD := $(ROOT)/build

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -I$(ROOT)/include -I.
HIPFLAGS := $(CXXFLAGS) --offload-arch=$(ARCH)

all: bench_hip_$(ARCH)

bench_hip_$(ARCH): popsieve_hip.hip bench_hip.cpp popsieve_hip.h $(ROOT)/include/popsieve.h $(BUILD)/libpopsieve.so
	$(HIPCC) $(HIPFLAGS) popsieve_hip.hip bench_hip.cpp -L$(BUILD) -Wl,-rpath,$(abspath $(BUILD)) -lpopsieve -lm -o $@

clean:
	rm -f bench_hip_*
