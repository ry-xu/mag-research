CXX ?= clang++
CXXFLAGS ?= -O3 -std=c++20 -pthread

all: skani_turbo skani_csr

skani_turbo: skani_turbo.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

skani_csr: skani_csr.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f skani_turbo skani_csr
