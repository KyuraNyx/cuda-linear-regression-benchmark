NVCC      := nvcc
ARCH      ?= sm_75
CXXFLAGS  := -O3 -arch=$(ARCH)
SRC       := src/cpp/linear_regression_cuda.cu
TARGET    := linear_regression_cuda

.PHONY: all run plot clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(CXXFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

plot:
	python3 src/python/plot_cpp_benchmark.py

clean:
	rm -f $(TARGET) *.csv
