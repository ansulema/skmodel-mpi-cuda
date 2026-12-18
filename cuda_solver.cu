#include <cuda_runtime.h>
#include <mpi.h>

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

constexpr int threads = 256;
constexpr int lanes = 32;
constexpr int maxBlocks = 1024;
constexpr double ax = -1.1, bx = 1.1;
constexpr double ay = -0.1, by = 1.1;

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct Options {
    int m = 80, n = 80, limit = 0;
    double tol = 1e-9;
    bool manufactured = false;
    std::string binary, output;
};

Options parse(int argc, char **argv) {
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
        else if (key == "--binary")
            opt.binary = value;
        else if (key == "--output")
            opt.output = value;
        else
            throw std::runtime_error("Unknown option: " + key);
    }
    if (opt.m < 3 || opt.n < 3 || !(opt.tol > 0) || !std::isfinite(opt.tol) ||
        opt.limit < 0 ||
        (opt.m + 1LL) * (opt.n + 1LL) > std::numeric_limits<int>::max() - maxBlocks * threads)
        throw std::runtime_error("Invalid grid, tolerance or iteration limit");
    if (!opt.limit)
        opt.limit = (opt.m - 1) * (opt.n - 1);
    return opt;
}

void selectDevice(int rank) {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int local, size, count;
    MPI_Comm_rank(node, &local);
    MPI_Comm_size(node, &size);
    check(cudaGetDeviceCount(&count));
    if (!count || (count > 1 && local >= count))
        throw std::runtime_error("Expected one visible GPU per local MPI rank");
    int device = count == 1 ? 0 : local;
    check(cudaSetDevice(device));
    char bus[32] = {};
    check(cudaDeviceGetPCIBusId(bus, sizeof(bus), device));
    std::vector<char> ids(size * sizeof(bus));
    MPI_Allgather(bus, sizeof(bus), MPI_CHAR, ids.data(), sizeof(bus), MPI_CHAR, node);
    MPI_Comm_free(&node);
    for (int i = 0; i < local; ++i)
        if (std::string(bus) == ids.data() + i * sizeof(bus))
            throw std::runtime_error("Two local MPI ranks share the same GPU");
}

struct Grid {
    int m, n, sx, sy, nx, ny, stride, cells;
    double hx, hy, ix, iy, penalty;

    __device__ int index(int k) const {
        return k + 2 * (k / ny) + stride + 1;
    }
};

struct Edge {
    int peer, first, ghost, step, length, offset;
};

Grid partition(const Options &opt, int rank, int size, std::vector<Edge> &edges) {
    int m = opt.m, n = opt.n, px = 0, py = 0;
    double best = std::numeric_limits<double>::max();
    for (int x = 1; x <= size; ++x) {
        if (size % x)
            continue;
        int y = size / x;
        int minX = m / x + 1, maxX = minX + (m % x != 0);
        int minY = n / y + 1, maxY = minY + (n % y != 0);
        if (minX < 3 || minY < 3 || 2 * minX < maxY || 2 * minY < maxX)
            continue;
        double score = std::abs(std::log(double(m) * y / (double(n) * x)));
        if (score < best) {
            best = score;
            px = x;
            py = y;
        }
    }
    if (!px)
        throw std::runtime_error("No process grid with local aspect ratio in [1/2, 2]");

    int cx = rank / py, cy = rank % py;
    int sx = 1 + cx * (m / px) + std::min(cx, m % px);
    int sy = 1 + cy * (n / py) + std::min(cy, n % py);
    int nx = m / px + (cx < m % px) - (cx == px - 1);
    int ny = n / py + (cy < n % py) - (cy == py - 1);
    int stride = ny + 2;
    int offset = 0;
    auto add = [&](int peer, int first, int ghost, int step, int length) {
        edges.push_back({peer, first, ghost, step, length, offset});
        offset += length;
    };
    if (cx > 0)
        add(rank - py, stride + 1, 1, 1, ny);
    if (cx + 1 < px)
        add(rank + py, nx * stride + 1, (nx + 1) * stride + 1, 1, ny);
    if (cy > 0)
        add(rank - 1, stride + 1, stride, stride, nx);
    if (cy + 1 < py)
        add(rank + 1, stride + ny, stride + ny + 1, stride, nx);

    double hx = (bx - ax) / m, hy = (by - ay) / n;
    double h = std::max(hx, hy), eps = h * h;
    return {m, n, sx, sy, nx, ny, stride, nx * ny, hx, hy,
            1 / (hx * hx), 1 / (hy * hy), 1 / (eps * eps)};
}

struct Point {
    double x, y;
};

__device__ double side(Point p, int k, double x, double y, double hx, double hy) {
    if (k == 0)
        return y + hy * p.y;
    if (k == 1)
        return x + y + hx * p.x + hy * p.y;
    return 1 - x - 2 * y - hx * p.x - 2 * hy * p.y;
}

__device__ double area(double x, double y, double hx, double hy) {
    if (y - hy / 2 >= 0 && x + y - (hx + hy) / 2 >= 0 &&
        1 - x - 2 * y - (hx + 2 * hy) / 2 >= 0)
        return 1;
    if (y + hy / 2 <= 0 || x + y + (hx + hy) / 2 <= 0 ||
        1 - x - 2 * y + (hx + 2 * hy) / 2 <= 0)
        return 0;

    Point a[8] = {{-.5, -.5}, {.5, -.5}, {.5, .5}, {-.5, .5}}, b[8];
    Point *p = a, *q = b;
    int count = 4;
    for (int k = 0; k < 3; ++k) {
        int next = 0;
        for (int i = 0; i < count; ++i) {
            Point u = p[i], v = p[(i + 1) % count];
            double s = side(u, k, x, y, hx, hy), t = side(v, k, x, y, hx, hy);
            if (s >= 0)
                q[next++] = u;
            if ((s >= 0) != (t >= 0)) {
                double f = s / (s - t);
                q[next++] = {u.x + f * (v.x - u.x), u.y + f * (v.y - u.y)};
            }
        }
        if (next < 3)
            return 0;
        count = next;
        Point *tmp = p;
        p = q;
        q = tmp;
    }
    double sum = 0;
    for (int i = 0; i < count; ++i) {
        Point u = p[i], v = p[(i + 1) % count];
        sum += u.x * v.y - u.y * v.x;
    }
    return fmin(1., fabs(sum) / 2);
}

struct Fields {
    double *w, *r, *p, *work, *diag, *rhs;
};

__device__ int tid() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ double shuffleDown(double value, int step) {
#if CUDART_VERSION >= 9000
    return __shfl_down_sync(0xffffffffu, value, step);
#else
    int lo = __shfl_down(__double2loint(value), step);
    int hi = __shfl_down(__double2hiint(value), step);
    return __hiloint2double(hi, lo);
#endif
}

__device__ void storeWarp(double2 v, double2 *out) {
    for (int step = lanes / 2; step; step /= 2) {
        v.x += shuffleDown(v.x, step);
        v.y += shuffleDown(v.y, step);
    }
    if (threadIdx.x % lanes == 0)
        out[tid() / lanes] = v;
}

__global__ void reducePairs(const double2 *input, int count, double2 *out) {
    double2 sum = {0, 0};
    for (int k = tid(); k < count; k += blockDim.x * gridDim.x) {
        sum.x += input[k].x;
        sum.y += input[k].y;
    }
    storeWarp(sum, out);
}

__global__ void assemble(Grid g, Fields a, bool manufactured) {
    for (int k = tid(); k < g.cells; k += blockDim.x * gridDim.x) {
        int i = g.sx + k / g.ny, j = g.sy + k % g.ny, t = g.index(k);
        double x = ax + i * g.hx, y = ay + j * g.hy;
        double f = area(x, y, g.hx, g.hy), q = (1 - f) * g.penalty;
        double exact = sin(x + y);
        double b = (manufactured ? 2 * exact : f) + q * exact;
        if (i == 1)
            b += g.ix * sin(ax + y);
        if (i == g.m - 1)
            b += g.ix * sin(bx + y);
        if (j == 1)
            b += g.iy * sin(x + ay);
        if (j == g.n - 1)
            b += g.iy * sin(x + by);
        a.rhs[t] = b;
        a.diag[t] = 2 * g.ix + 2 * g.iy + q;
    }
}

__device__ double stencil(Grid g, Fields a, const double *u, int t) {
    return a.diag[t] * u[t] - g.ix * (u[t - g.stride] + u[t + g.stride])
                            - g.iy * (u[t - 1] + u[t + 1]);
}

__global__ void resetDirection(Grid g, Fields a, bool initial, double2 *out) {
    double2 sum = {0, 0};
    for (int k = tid(); k < g.cells; k += blockDim.x * gridDim.x) {
        int t = g.index(k);
        double r = initial ? a.rhs[t] : a.rhs[t] - stencil(g, a, a.w, t);
        double z = r / a.diag[t];
        a.r[t] = r;
        a.p[t] = z;
        sum.x += r * z;
        sum.y += r * r;
    }
    storeWarp(sum, out);
}

__global__ void apply(Grid g, Fields a, double2 *out) {
    double2 sum = {0, 0};
    for (int k = tid(); k < g.cells; k += blockDim.x * gridDim.x) {
        int t = g.index(k);
        double p = a.p[t], ap = stencil(g, a, a.p, t);
        a.work[t] = ap;
        sum.x += p * ap;
        sum.y += p * p;
    }
    storeWarp(sum, out);
}

__global__ void update(Grid g, Fields a, double alpha, double2 *out) {
    double2 sum = {0, 0};
    for (int k = tid(); k < g.cells; k += blockDim.x * gridDim.x) {
        int t = g.index(k);
        double w = a.w[t] + alpha * a.p[t];
        double r = a.r[t] - alpha * a.work[t];
        double z = r / a.diag[t];
        a.w[t] = w;
        a.r[t] = r;
        a.work[t] = z;
        sum.x += r * z;
        sum.y -= .5 * (a.rhs[t] + r) * w;
    }
    storeWarp(sum, out);
}

__global__ void nextDirection(Grid g, double *p, const double *z, double beta) {
    for (int k = tid(); k < g.cells; k += blockDim.x * gridDim.x) {
        int t = g.index(k);
        p[t] = z[t] + beta * p[t];
    }
}

__global__ void rollback(Grid g, Fields a, double alpha) {
    for (int k = tid(); k < g.cells; k += blockDim.x * gridDim.x) {
        int t = g.index(k);
        a.w[t] -= alpha * a.p[t];
    }
}

__global__ void solutionError(Grid g, const double *w, double2 *out) {
    double2 sum = {0, 0};
    for (int k = tid(); k < g.cells; k += blockDim.x * gridDim.x) {
        double x = ax + (g.sx + k / g.ny) * g.hx;
        double y = ay + (g.sy + k % g.ny) * g.hy;
        double delta = w[g.index(k)] - sin(x + y);
        sum.x += delta * delta;
    }
    storeWarp(sum, out);
}

__global__ void pack(Edge e, const double *u, double *buffer) {
    int k = tid();
    if (k < e.length)
        buffer[e.offset + k] = u[e.first + k * e.step];
}

__global__ void unpack(Edge e, double *u, const double *buffer) {
    int k = tid();
    if (k < e.length)
        u[e.ghost + k * e.step] = buffer[e.offset + k];
}

enum Phase {
    Init, Solve, Cleanup, Zero, Assembly, InitialDirection, Operator, Update,
    Direction, Rollback, Residual, Reduction, Pack, Unpack, H2D, D2H, HaloMPI,
    SumMPI, Error, Output, PhaseCount
};

const char *phaseNames[] = {
    "init_s", "seconds", "cleanup_s", "zero_s", "assembly_s", "initial_direction_s",
    "operator_s", "update_s", "direction_s", "rollback_s", "residual_s", "reduction_s",
    "pack_s", "unpack_s", "h2d_s", "d2h_s", "mpi_halo_s", "mpi_sum_s", "error_s", "output_s"
};
static_assert(sizeof(phaseNames) / sizeof(phaseNames[0]) == PhaseCount, "Missing timer name");

struct Timings {
    double seconds[PhaseCount] = {};
    cudaEvent_t events[16];
    Phase phases[15];
    int pending = 0;

    Timings() {
        for (auto &event : events)
            check(cudaEventCreate(&event));
    }

    ~Timings() {
        for (auto event : events)
            cudaEventDestroy(event);
    }

    void begin() {
        if (!pending)
            check(cudaEventRecord(events[0]));
    }

    void mark(Phase phase) {
        check(cudaGetLastError());
        if (pending == 15)
            throw std::runtime_error("Too many pending GPU timers");
        phases[pending++] = phase;
        check(cudaEventRecord(events[pending]));
    }

    void sync() {
        if (!pending)
            return;
        check(cudaEventSynchronize(events[pending]));
        for (int i = 0; i < pending; ++i) {
            float ms;
            check(cudaEventElapsedTime(&ms, events[i], events[i + 1]));
            seconds[phases[i]] += ms * 1e-3;
        }
        pending = 0;
    }
};

template <typename T>
T *allocate(size_t count, bool host = false) {
    void *ptr = nullptr;
    if (host)
        check(cudaMallocHost(&ptr, count * sizeof(T)));
    else
        check(cudaMalloc(&ptr, count * sizeof(T)));
    return static_cast<T *>(ptr);
}

class Halo {
    const std::vector<Edge> &edges;
    Timings &time;
    size_t length = 0;
    double *device = nullptr, *send = nullptr, *recv = nullptr;

public:
    Halo(const std::vector<Edge> &edges, Timings &time) : edges(edges), time(time) {
        for (const Edge &e : edges)
            length += e.length;
        if (length) {
            device = allocate<double>(length);
            send = allocate<double>(length, true);
            recv = allocate<double>(length, true);
        }
    }

    ~Halo() {
        if (length) {
            cudaFree(device);
            cudaFreeHost(send);
            cudaFreeHost(recv);
        }
    }

    void exchange(double *u) {
        if (!length)
            return;
        time.begin();
        for (const Edge &e : edges) {
            int blocks = (e.length + threads - 1) / threads;
            pack<<<blocks, threads>>>(e, u, device);
        }
        time.mark(Pack);
        check(cudaMemcpyAsync(send, device, length * sizeof(double), cudaMemcpyDeviceToHost));
        time.mark(D2H);
        time.sync();

        auto start = Clock::now();
        for (const Edge &e : edges) {
            MPI_Sendrecv(send + e.offset, e.length, MPI_DOUBLE, e.peer, 0,
                         recv + e.offset, e.length, MPI_DOUBLE, e.peer, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        time.seconds[HaloMPI] += elapsed(start);

        time.begin();
        check(cudaMemcpyAsync(device, recv, length * sizeof(double), cudaMemcpyHostToDevice));
        time.mark(H2D);
        for (const Edge &e : edges) {
            int blocks = (e.length + threads - 1) / threads;
            unpack<<<blocks, threads>>>(e, u, device);
        }
        time.mark(Unpack);
    }
};

class ReductionBuffer {
    int warps;
    double2 *scratch, *host;
    Timings &time;

public:
    double2 *partial;

    ReductionBuffer(int blocks, Timings &time) : warps(blocks * threads / lanes), time(time) {
        partial = allocate<double2>(warps);
        scratch = allocate<double2>((warps + threads - 1) / threads);
        host = allocate<double2>(1, true);
    }

    ~ReductionBuffer() {
        cudaFree(partial);
        cudaFree(scratch);
        cudaFreeHost(host);
    }

    double2 sum(const Grid &g) {
        double2 *input = partial, *out = scratch;
        int count = warps;
        while (count > 1) {
            int blocks = (count + threads - 1) / threads;
            reducePairs<<<blocks, lanes>>>(input, count, out);
            count = blocks;
            std::swap(input, out);
        }
        time.mark(Reduction);
        check(cudaMemcpyAsync(host, input, sizeof(double2), cudaMemcpyDeviceToHost));
        time.mark(D2H);
        time.sync();

        double local[] = {host->x, host->y}, global[2];
        auto start = Clock::now();
        MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        time.seconds[SumMPI] += elapsed(start);
        double weight = g.hx * g.hy;
        if (!std::isfinite(global[0]) || !std::isfinite(global[1]))
            throw std::runtime_error("Non-finite global sum");
        return {global[0] * weight, global[1] * weight};
    }
};

struct Result {
    int iterations = 0;
    double step = 0, relative = 1, error = 0;
    bool converged = false;
};

Result solve(const Grid &g, Fields a, const Options &opt, int blocks,
             Halo &halo, ReductionBuffer &sums, Timings &time) {
    Result result;
    time.begin();
    resetDirection<<<blocks, threads>>>(g, a, true, sums.partial);
    time.mark(InitialDirection);
    double2 init = sums.sum(g);
    double rho = init.x, normB = std::sqrt(init.y), functional = 0;
    if (!(normB > 0))
        throw std::runtime_error("Zero right-hand side");

    while (result.iterations < opt.limit) {
        halo.exchange(a.p);
        time.begin();
        apply<<<blocks, threads>>>(g, a, sums.partial);
        time.mark(Operator);
        double2 products = sums.sum(g);
        if (!(products.x > 0 && rho > 0))
            throw std::runtime_error("PCG breakdown");
        double alpha = rho / products.x;
        result.step = std::abs(alpha) * std::sqrt(products.y);

        time.begin();
        update<<<blocks, threads>>>(g, a, alpha, sums.partial);
        time.mark(Update);
        double2 next = sums.sum(g);
        ++result.iterations;

        bool restart = next.y > functional + 1e-12 * std::max(1., std::abs(functional));
        if (restart) {
            time.begin();
            rollback<<<blocks, threads>>>(g, a, alpha);
            time.mark(Rollback);
            result.step = 1e100;
        } else {
            functional = next.y;
        }

        if (restart || result.step < opt.tol || result.iterations % 50 == 0 ||
            result.iterations == opt.limit || next.x == 0) {
            halo.exchange(a.w);
            time.begin();
            resetDirection<<<blocks, threads>>>(g, a, false, sums.partial);
            time.mark(Residual);
            double2 residual = sums.sum(g);
            rho = residual.x;
            result.relative = std::sqrt(residual.y) / normB;
            if (!restart && result.step < opt.tol && result.relative < 1e-8) {
                result.converged = true;
                break;
            }
        } else {
            time.begin();
            nextDirection<<<blocks, threads>>>(g, a.p, a.work, next.x / rho);
            time.mark(Direction);
            rho = next.x;
        }
    }
    return result;
}

void writeSolution(const Options &opt, const Grid &g, const double *w,
                   int rank, int size, Timings &time) {
    if (opt.output.empty() && opt.binary.empty())
        return;
    std::vector<double> values(g.cells);
    auto start = Clock::now();
    size_t width = g.ny * sizeof(double);
    check(cudaMemcpy2D(values.data(), width, w + g.stride + 1, g.stride * sizeof(double),
                       width, g.nx, cudaMemcpyDeviceToHost));
    time.seconds[D2H] += elapsed(start);
    start = Clock::now();
    std::string suffix = ".rank" + std::to_string(rank);
    if (!opt.binary.empty()) {
        std::ofstream file(opt.binary + suffix + ".bin", std::ios::binary);
        std::int32_t bounds[] = {g.sx, g.sy, g.nx, g.ny};
        file.write(reinterpret_cast<const char *>(bounds), sizeof(bounds));
        file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(double));
        file.close();
        if (!file)
            throw std::runtime_error("Cannot write solution block");
    }
    if (!opt.output.empty()) {
        std::ofstream file(opt.output + (size > 1 ? suffix : "") + ".csv");
        file << "i,j,x,y,u,inside\n" << std::setprecision(17);
        for (int k = 0; k < g.cells; ++k) {
            int i = g.sx + k / g.ny, j = g.sy + k % g.ny;
            double x = ax + i * g.hx, y = ay + j * g.hy;
            bool inside = y >= 0 && x + y >= 0 && x + 2 * y <= 1;
            file << i << ',' << j << ',' << x << ',' << y << ',' << values[k]
                 << ',' << inside << '\n';
        }
        file.close();
        if (!file)
            throw std::runtime_error("Cannot write solution CSV");
    }
    time.seconds[Output] += elapsed(start);
}

int main(int argc, char **argv) {
    auto start = Clock::now();
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    try {
        Options opt = parse(argc, argv);
        std::vector<Edge> edges;
        Grid g = partition(opt, rank, size, edges);
        selectDevice(rank);
        int blocks = std::min(maxBlocks, (g.cells + threads - 1) / threads);
        size_t length = size_t(g.nx + 2) * g.stride;
        Result result;
        double local[PhaseCount], maxima[PhaseCount];
        Clock::time_point cleanup;
        {
            Timings time;
            Halo halo(edges, time);
            ReductionBuffer sums(blocks, time);
            double *data = allocate<double>(6 * length);
            Fields a = {data, data + length, data + 2 * length, data + 3 * length,
                        data + 4 * length, data + 5 * length};
            time.begin();
            check(cudaMemset(a.w, 0, length * sizeof(double)));
            check(cudaMemset(a.p, 0, length * sizeof(double)));
            time.mark(Zero);
            assemble<<<blocks, threads>>>(g, a, opt.manufactured);
            time.mark(Assembly);
            time.sync();
            MPI_Barrier(MPI_COMM_WORLD);
            time.seconds[Init] = elapsed(start);

            auto begin = Clock::now();
            result = solve(g, a, opt, blocks, halo, sums, time);
            time.seconds[Solve] = elapsed(begin);
            if (opt.manufactured) {
                time.begin();
                solutionError<<<blocks, threads>>>(g, a.w, sums.partial);
                time.mark(Error);
                result.error = std::sqrt(sums.sum(g).x);
            }
            writeSolution(opt, g, a.w, rank, size, time);
            std::copy(time.seconds, time.seconds + PhaseCount, local);
            cleanup = Clock::now();
            check(cudaFree(data));
        }
        local[Cleanup] = elapsed(cleanup);
        MPI_Reduce(local, maxima, PhaseCount, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        auto finish = Clock::now();
        MPI_Finalize();
        double finalize = elapsed(finish), total = elapsed(start);
        if (rank == 0) {
            std::cout << "M,N,processes,gpus,iterations,step_norm,relative_residual,"
                         "manufactured_L2,converged";
            for (const char *name : phaseNames)
                std::cout << ',' << name;
            std::cout << ",mpi_finalize_root_s,total_s\n" << std::setprecision(12)
                      << g.m << ',' << g.n << ',' << size << ',' << size << ','
                      << result.iterations << ',' << result.step << ',' << result.relative
                      << ',' << result.error << ',' << result.converged;
            for (double seconds : maxima)
                std::cout << ',' << seconds;
            std::cout << ',' << finalize << ',' << total << '\n';
        }
        return result.converged ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
