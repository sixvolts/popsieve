HIPCC ?= hipcc
ARCH  ?= gfx1030
ROOT  := ../..
BUILD := $(ROOT)/build

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -I$(ROOT)/include -I.
HIPFLAGS := $(CXXFLAGS) --offload-arch=$(ARCH)

all: bench_hip_$(ARCH)

bench_hip_$(ARCH): vspark_hip.hip bench_hip.cpp vspark_hip.h $(ROOT)/include/vspark.h $(BUILD)/libvspark.so
	$(HIPCC) $(HIPFLAGS) vspark_hip.hip bench_hip.cpp -L$(BUILD) -Wl,-rpath,$(abspath $(BUILD)) -lvspark -lm -o $@

clean:
	rm -f bench_hip_*
