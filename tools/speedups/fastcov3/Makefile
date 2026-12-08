CXX ?= clang++
CXXFLAGS ?= -O3 -std=c++20 -pthread
LDFLAGS ?= -ldeflate

all: fastcov3_kcov

fastcov3_kcov: fastcov3_kcov.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f fastcov3_kcov
