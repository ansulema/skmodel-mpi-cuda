#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;

enum Phase {
    Solve, Init, Cleanup, Allocate, Assembly, CopyRhs, InitialDirection,
    Operator, Dot, Update, Functional, Rollback, Residual, Precondition,
    Direction, Pack, Unpack, HaloMPI, SumMPI, ErrorNorm, Output, PhaseCount
};

struct Timings {
    Clock::time_point start = Clock::now(), cleanup;
    double seconds[PhaseCount] = {};

    void add(Phase phase, Clock::time_point since) {
        seconds[phase] += std::chrono::duration<double>(Clock::now() - since).count();
    }
};

struct Options {
    int m = 80, n = 80, limit = 0;
    double tol = 1e-9;
    bool manufactured = false;
    std::string output, binary;
};

inline Options options(int argc, char **argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--manufactured") {
            opt.manufactured = true;
            continue;
        }
        if (++i == argc)
            throw std::runtime_error("Missing value for " + key);
        std::string value = argv[i];
        if (key == "--M")
            opt.m = std::stoi(value);
        else if (key == "--N")
            opt.n = std::stoi(value);
        else if (key == "--tol")
            opt.tol = std::stod(value);
        else if (key == "--max-iters")
            opt.limit = std::stoi(value);
        else if (key == "--output")
            opt.output = value;
        else if (key == "--binary")
            opt.binary = value;
        else
            throw std::runtime_error("Unknown option: " + key);
    }
    if (opt.m < 3 || opt.n < 3 || !(opt.tol > 0) || !std::isfinite(opt.tol) ||
        opt.limit < 0 || (opt.m + 1LL) * (opt.n + 1LL) > std::numeric_limits<int>::max())
        throw std::runtime_error("Invalid grid, tolerance or iteration limit");
    if (!opt.limit)
        opt.limit = (opt.m - 1) * (opt.n - 1);
    return opt;
}

struct Point {
    double x, y;
};

inline double area(double x, double y, double hx, double hy) {
    if (y - hy / 2 >= 0 && x + y - (hx + hy) / 2 >= 0 &&
        1 - x - 2 * y - (hx + 2 * hy) / 2 >= 0)
        return 1;
    if (y + hy / 2 <= 0 || x + y + (hx + hy) / 2 <= 0 ||
        1 - x - 2 * y + (hx + 2 * hy) / 2 <= 0)
        return 0;

    std::vector<Point> p = {{-.5, -.5}, {.5, -.5}, {.5, .5}, {-.5, .5}};
    for (int k = 0; k < 3; k++) {
        auto f = [&](Point a) {
            return k == 0 ? y + hy * a.y
                          : (k == 1 ? x + y + hx * a.x + hy * a.y
                                    : 1 - x - 2 * y - hx * a.x - 2 * hy * a.y);
        };
        std::vector<Point> q;
        for (size_t i = 0; i < p.size(); i++) {
            Point a = p[i], b = p[(i + 1) % p.size()];
            double fa = f(a), fb = f(b);
            if (fa >= 0)
                q.push_back(a);
            if ((fa >= 0) != (fb >= 0)) {
                double t = fa / (fa - fb);
                q.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
            }
        }
        p = q;
    }
    double s = 0;
    for (size_t i = 0; i < p.size(); i++)
        s +=
            p[i].x * p[(i + 1) % p.size()].y - p[i].y * p[(i + 1) % p.size()].x;
    return std::max(0., std::min(1., std::abs(s) / 2));
}

struct Result {
    int iterations;
    double step, relative, error;
    bool converged;
};

inline void printResult(const Options &opt, const Result &result, int size,
                        int threads, const double *seconds, double finalize, double total) {
    std::cout << "M,N,processes,threads,iterations,seconds,step_norm,relative_residual,"
                 "manufactured_L2,converged,init_s,cleanup_s,allocation_s,assembly_s,"
                 "copy_rhs_s,initial_direction_s,operator_s,dot_s,update_s,functional_s,"
                 "rollback_s,residual_s,precondition_s,direction_s,pack_s,unpack_s,"
                 "mpi_halo_s,mpi_sum_s,error_s,output_s,mpi_finalize_root_s,total_s\n"
              << std::setprecision(12) << opt.m << ',' << opt.n << ',' << size << ','
              << threads << ',' << result.iterations << ',' << seconds[Solve] << ','
              << result.step << ',' << result.relative << ',' << result.error << ','
              << result.converged;
    for (int i = Init; i < PhaseCount; ++i)
        std::cout << ',' << seconds[i];
    std::cout << ',' << finalize << ',' << total << '\n';
}

template <class Solver>
int run(int argc, char **argv, Solver solve) {
    Timings time;
    int rank = 0, size = 1, threads = 1;
#ifdef USE_MPI
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED)
        MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    try {
        Options opt = options(argc, argv);
#ifdef _OPENMP
        omp_set_dynamic(0);
#pragma omp parallel
        {
#pragma omp single
            threads = omp_get_num_threads();
        }
        if (threads != omp_get_max_threads())
            throw std::runtime_error("Unexpected OpenMP team size");
#ifdef USE_MPI
        int expected = threads;
        MPI_Bcast(&expected, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (expected != threads)
            throw std::runtime_error("Inconsistent OpenMP team sizes");
#endif
#endif
        Result result = solve(opt, rank, size, time);
        time.add(Cleanup, time.cleanup);
        double finalize = 0;
        const double *seconds = time.seconds;
#ifdef USE_MPI
        double maxima[PhaseCount];
        MPI_Reduce(time.seconds, maxima, PhaseCount, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        seconds = maxima;
        auto finish = Clock::now();
        MPI_Finalize();
        finalize = std::chrono::duration<double>(Clock::now() - finish).count();
#endif
        double total = std::chrono::duration<double>(Clock::now() - time.start).count();
        if (rank == 0)
            printResult(opt, result, size, threads, seconds, finalize, total);
        return result.converged ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }
}
