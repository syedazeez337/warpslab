CXX ?= g++
CXXFLAGS ?= -O3 -march=native -shared -fPIC -std=c++17 -pthread
LDFLAGS ?= -ldl

TARGET := csrc/libwarpslab_fastio.so
SRC := csrc/warpslab_fastio.cpp

.PHONY: all clean charts

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

charts:
	python3 benchmarks/generate_charts.py

clean:
	rm -f $(TARGET)
