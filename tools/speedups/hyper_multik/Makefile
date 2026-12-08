CXX ?= clang++
CXXFLAGS ?= -O3 -std=c++20 -fopenmp
LDFLAGS ?= -ldeflate

all: hyper_multik

hyper_multik: hyper_multik.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f hyper_multik
