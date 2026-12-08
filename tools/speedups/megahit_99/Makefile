CXX ?= clang++
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  BREW_PREFIX := $(shell brew --prefix 2>/dev/null || echo /opt/homebrew)
  CXXFLAGS ?= -O3 -std=c++20 -Xpreprocessor -fopenmp -I$(BREW_PREFIX)/opt/libomp/include -I$(BREW_PREFIX)/include
  LDFLAGS  ?= -L$(BREW_PREFIX)/opt/libomp/lib -lomp -L$(BREW_PREFIX)/lib -ldeflate
else
  CXXFLAGS ?= -O3 -std=c++20 -fopenmp
  LDFLAGS  ?= -ldeflate
endif

all: megahit_99

megahit_99: megahit_99.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f megahit_99
