NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCCFLAGS ?= -O3 -std=c++11
MPICXX ?= mpicxx
CXXFLAGS ?= -O3 -std=c++11
OMPFLAGS ?= -fopenmp
MPIFLAGS ?= -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX

.PHONY: all cpu clean FORCE
all: cuda_solver cpu
cpu: serial_solver openmp_solver mpi_solver hybrid_solver

serial_solver: openmp_solver.cpp cpu_common.h
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

openmp_solver: openmp_solver.cpp cpu_common.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< $(LDFLAGS) -o $@

mpi_solver: mpi_solver.cpp cpu_common.h
	$(MPICXX) $(CXXFLAGS) $(MPIFLAGS) $< $(LDFLAGS) -o $@

hybrid_solver: hybrid_solver.cpp cpu_common.h
	$(MPICXX) $(CXXFLAGS) $(MPIFLAGS) $(OMPFLAGS) $< $(LDFLAGS) -o $@

cuda_solver: cuda_solver.cu FORCE
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin $(HOST_COMP) \
		$(MPIFLAGS) $< -o $@ -lstdc++

clean:
	$(RM) cuda_solver serial_solver openmp_solver mpi_solver hybrid_solver
