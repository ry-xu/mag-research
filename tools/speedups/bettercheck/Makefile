CXX ?= clang++
UNAME_M := $(shell uname -m)

CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -pthread
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
  CXXFLAGS += -mcpu=native
else ifeq ($(UNAME_M),x86_64)
  CXXFLAGS += -march=native
endif

all: bettercheck build_ko_sketch

bettercheck: bettercheck.cpp bettercheck_hmm.hpp ko_sketch.hpp spur_strain.hpp gbdt_forest.hpp
	$(CXX) $(CXXFLAGS) -o $@ bettercheck.cpp -lz

build_ko_sketch: build_ko_sketch.cpp
	$(CXX) $(CXXFLAGS) -o $@ build_ko_sketch.cpp

clean:
	rm -f bettercheck build_ko_sketch

.PHONY: all clean
