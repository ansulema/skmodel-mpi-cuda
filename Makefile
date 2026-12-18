NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCCFLAGS ?= -O3 -std=c++11

.PHONY: all clean FORCE
all: cuda_solver

cuda_solver: cuda_solver.cu FORCE
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin $(HOST_COMP) \
		-DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX $< -o $@ -lstdc++

clean:
	$(RM) cuda_solver
