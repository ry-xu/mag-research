CXX ?= c++
UNAME_M := $(shell uname -m)

CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -pthread
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
  CXXFLAGS += -mcpu=native
else ifeq ($(UNAME_M),x86_64)
  CXXFLAGS += -march=native
endif

all: bm-qc

bm-qc: src/bm_qc.cpp src/fastscg_core.hpp src/rna_scanner.hpp src/scguard_core.hpp src/gbdt_core.hpp src/xking_addons.hpp
	$(CXX) $(CXXFLAGS) -Isrc -o $@ src/bm_qc.cpp -lz

clean:
	rm -f bm-qc

.PHONY: all clean
