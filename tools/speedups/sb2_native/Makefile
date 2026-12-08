CXX ?= clang++
CXXFLAGS ?= -O3 -std=c++20 -fopenmp
# macOS Apple Silicon (uses Accelerate CPU BLAS + Homebrew htslib/libomp):
LDFLAGS ?= -lhts -lz -framework Accelerate

all: sb2_native sb2_native_depth

sb2_native: sb2_native.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

sb2_native_depth: sb2_native_depth.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f sb2_native sb2_native_depth
