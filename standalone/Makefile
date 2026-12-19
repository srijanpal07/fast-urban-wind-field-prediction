# Standalone (no PyTorch) build of the GroupNorm kernels + test/benchmark harness.
#   make            build ./groupnorm_bench
#   make run        correctness tests + full timing sweep -> ../results/standalone_sweep.csv
#   make quick      correctness tests + short sweep
#   make clean

NVCC      ?= nvcc
ARCH      ?= -gencode=arch=compute_89,code=sm_89   # RTX 5000 Ada; change for other GPUs
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo $(ARCH)
CXXFLAGS  ?= -O3 -std=c++17

SRC_DIR = ../csrc
TARGET  = groupnorm_bench
OBJS    = main.o groupnorm_kernels.o groupnorm_cpu.o

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^

main.o: main.cu $(SRC_DIR)/groupnorm.h
	$(NVCC) $(NVCCFLAGS) -I$(SRC_DIR) -c $< -o $@

groupnorm_kernels.o: $(SRC_DIR)/groupnorm_kernels.cu $(SRC_DIR)/groupnorm.h
	$(NVCC) $(NVCCFLAGS) -I$(SRC_DIR) -c $< -o $@

groupnorm_cpu.o: $(SRC_DIR)/groupnorm_cpu.cpp $(SRC_DIR)/groupnorm.h
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) -I$(shell dirname $$(which $(NVCC)))/../include -c $< -o $@

run: $(TARGET)
	./$(TARGET) --csv ../results/standalone_sweep.csv

quick: $(TARGET)
	./$(TARGET) --quick

clean:
	rm -f $(TARGET) $(OBJS)

.PHONY: all run quick clean
