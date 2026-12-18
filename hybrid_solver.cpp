#define USE_MPI
#include <cstdint>
#include "cpu_common.h"

Result solve(const Options &opt, int rank, int size, Timings &time) {
    const int M = opt.m, N = opt.n, maxit = opt.limit;
    const double tol = opt.tol;
    const bool manufactured = opt.manufactured;
    const std::string &output = opt.output, &binary = opt.binary;
    auto allocation = Clock::now();
    double ax = -1.1, bx = 1.1, ay = -.1, by = 1.1, hx = (bx - ax) / M,
           hy = (by - ay) / N, eps = std::pow(std::max(hx, hy), 2);
    int px = 0, py = 0;
    double best = 1e100;
    for (int p = 1; p <= size; p++)
        if (size % p == 0) {
            int q = size / p;
            int minx = M / p + 1, maxx = (M + p - 1) / p + 1,
                miny = N / q + 1, maxy = (N + q - 1) / q + 1;
            if (M / p < 2 || N / q < 2 || 2 * minx < maxy ||
                2 * miny < maxx)
                continue;
            double score = std::abs(std::log(double(M) * q / (N * p)));
            if (score < best) {
                best = score;
                px = p;
                py = q;
            }
        }
    if (!px)
        throw std::runtime_error(
            "No process grid satisfies local node aspect ratio [1/2,2]");
    int cx = rank / py, cy = rank % py;
    auto count = [](int n, int p, int c) { return n / p + (c < n % p); };
    auto start = [](int n, int p, int c) {
        return 1 + c * (n / p) + std::min(c, n % p);
    };
    int nx = count(M, px, cx) - (cx == px - 1),
        ny = count(N, py, cy) - (cy == py - 1), sx = start(M, px, cx),
        sy = start(N, py, cy), stride = ny + 2, L = (nx + 2) * stride;
    auto id = [&](int i, int j) { return i * stride + j; };
    std::vector<double> w(L), r(L), z(L), p(L), ap(L), diag(L), rhs(L);
    time.add(Allocate, allocation);
    auto assembly = Clock::now();
    double ix = 1 / (hx * hx), iy = 1 / (hy * hy);
    auto exact = [](double x, double y) { return std::sin(x + y); };
#pragma omp parallel for schedule(static)
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++) {
            int t = id(i, j), gi = sx + i - 1, gj = sy + j - 1;
            double x = ax + gi * hx, y = ay + gj * hy,
                   f = area(x, y, hx, hy), q = (1 - f) / (eps * eps);
            diag[t] = 2 * ix + 2 * iy + q;
            rhs[t] = (manufactured ? 2 * exact(x, y) : f) + q * exact(x, y);
            if (gi == 1)
                rhs[t] += ix * exact(ax, y);
            if (gi == M - 1)
                rhs[t] += ix * exact(bx, y);
            if (gj == 1)
                rhs[t] += iy * exact(x, ay);
            if (gj == N - 1)
                rhs[t] += iy * exact(x, by);
        }
    time.add(Assembly, assembly);

    auto sum = [&](double x) {
        double y;
        auto start = Clock::now();
        MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        time.add(SumMPI, start);
        return y;
    };
    auto dot = [&](const std::vector<double> &a,
                   const std::vector<double> &b) {
        auto start = Clock::now();
        double s = 0;
#pragma omp parallel for schedule(static) reduction(+ : s)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++)
                s += a[id(i, j)] * b[id(i, j)];
        time.add(Dot, start);
        return sum(s) * hx * hy;
    };
    std::vector<double> send(nx), recv(nx);
    auto apply = [&](std::vector<double> &a, std::vector<double> &b) {
        int left = cx ? rank - py : MPI_PROC_NULL,
            right = cx + 1 < px ? rank + py : MPI_PROC_NULL,
            down = cy ? rank - 1 : MPI_PROC_NULL,
            up = cy + 1 < py ? rank + 1 : MPI_PROC_NULL;
        auto comm = Clock::now();
        MPI_Sendrecv(&a[id(1, 1)], ny, MPI_DOUBLE, left, 0,
                     &a[id(nx + 1, 1)], ny, MPI_DOUBLE, right, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&a[id(nx, 1)], ny, MPI_DOUBLE, right, 1, &a[id(0, 1)],
                     ny, MPI_DOUBLE, left, 1, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
        time.add(HaloMPI, comm);
        auto pack = Clock::now();
        for (int i = 1; i <= nx; i++)
            send[i - 1] = a[id(i, 1)];
        time.add(Pack, pack);
        comm = Clock::now();
        MPI_Sendrecv(send.data(), nx, MPI_DOUBLE, down, 2, recv.data(), nx,
                     MPI_DOUBLE, up, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        time.add(HaloMPI, comm);
        auto unpack = Clock::now();
        if (up != MPI_PROC_NULL)
            for (int i = 1; i <= nx; i++)
                a[id(i, ny + 1)] = recv[i - 1];
        time.add(Unpack, unpack);
        pack = Clock::now();
        for (int i = 1; i <= nx; i++)
            send[i - 1] = a[id(i, ny)];
        time.add(Pack, pack);
        comm = Clock::now();
        MPI_Sendrecv(send.data(), nx, MPI_DOUBLE, up, 3, recv.data(), nx,
                     MPI_DOUBLE, down, 3, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
        time.add(HaloMPI, comm);
        unpack = Clock::now();
        if (down != MPI_PROC_NULL)
            for (int i = 1; i <= nx; i++)
                a[id(i, 0)] = recv[i - 1];
        time.add(Unpack, unpack);
        auto op = Clock::now();
#pragma omp parallel for schedule(static)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                int t = id(i, j);
                b[t] = diag[t] * a[t] -
                       ix * (a[id(i - 1, j)] + a[id(i + 1, j)]) -
                       iy * (a[id(i, j - 1)] + a[id(i, j + 1)]);
            }
        time.add(Operator, op);
    };
    MPI_Barrier(MPI_COMM_WORLD);
    time.add(Init, time.start);
    auto begin = Clock::now();
    r = rhs;
    time.add(CopyRhs, begin);
    auto initial = Clock::now();
#pragma omp parallel for schedule(static)
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++) {
            int t = id(i, j);
            z[t] = r[t] / diag[t];
            p[t] = z[t];
        }
    time.add(InitialDirection, initial);
    double functional = 0;
    double rho = dot(r, z), bnorm = std::sqrt(dot(rhs, rhs)), step = 0,
           relative = 1;
    int it = 0;
    bool converged = false;
    for (; it < maxit;) {
        apply(p, ap);
        double denom = dot(p, ap);
        if (!(denom > 0) || !std::isfinite(denom))
            throw std::runtime_error("PCG breakdown");
        double alpha = rho / denom;
        auto update = Clock::now();
        double localJ = 0, directionNorm2 = 0;
#pragma omp parallel for schedule(static) reduction(+ : localJ, directionNorm2)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                int t = id(i, j);
                w[t] += alpha * p[t];
                r[t] -= alpha * ap[t];
                directionNorm2 += p[t] * p[t];
                localJ -= .5 * (rhs[t] + r[t]) * w[t];
            }
        time.add(Update, update);
        step = std::abs(alpha) * std::sqrt(sum(directionNorm2) * hx * hy);
        it++;
        double nextJ = sum(localJ) * hx * hy;
        bool restart =
            nextJ > functional + 1e-12 * std::max(1., std::abs(functional));
        if (restart) {
            auto rollback = Clock::now();
#pragma omp parallel for schedule(static)
            for (int i = 1; i <= nx; i++)
                for (int j = 1; j <= ny; j++) {
                    int t = id(i, j);
                    w[t] -= alpha * p[t];
                }
            time.add(Rollback, rollback);
            step = 1e100;
        } else
            functional = nextJ;

        if (restart || step < tol || it % 50 == 0 || it == maxit) {
            apply(w, ap);
            auto residual = Clock::now();
#pragma omp parallel for schedule(static)
            for (int i = 1; i <= nx; i++)
                for (int j = 1; j <= ny; j++) {
                    int t = id(i, j);
                    r[t] = rhs[t] - ap[t];
                }
            time.add(Residual, residual);
            relative = std::sqrt(dot(r, r)) / bnorm;
            if (step < tol && relative < 1e-8) {
                converged = true;
                break;
            }
            auto reset = Clock::now();

#pragma omp parallel for schedule(static)
            for (int i = 1; i <= nx; i++)
                for (int j = 1; j <= ny; j++) {
                    int t = id(i, j);
                    z[t] = r[t] / diag[t];
                    p[t] = z[t];
                }
            time.add(InitialDirection, reset);
            rho = dot(r, z);
            continue;
        }
        auto precondition = Clock::now();
#pragma omp parallel for schedule(static)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                int t = id(i, j);
                z[t] = r[t] / diag[t];
            }
        time.add(Precondition, precondition);
        double next = dot(r, z), beta = next / rho;
        rho = next;
        auto direction = Clock::now();
#pragma omp parallel for schedule(static)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                int t = id(i, j);
                p[t] = z[t] + beta * p[t];
            }
        time.add(Direction, direction);
    }
    time.add(Solve, begin);

    double error = 0;
    if (manufactured) {
        auto check = Clock::now();
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                double x = ax + (sx + i - 1) * hx, y = ay + (sy + j - 1) * hy;
                error += std::pow(w[id(i, j)] - exact(x, y), 2);
            }
        error = std::sqrt(sum(error) * hx * hy);
        time.add(ErrorNorm, check);
    }
    auto write = Clock::now();
    if (!binary.empty()) {
        std::ofstream out(binary + ".rank" + std::to_string(rank) + ".bin",
                          std::ios::binary);
        const std::int32_t bounds[] = {sx, sy, nx, ny};
        out.write(reinterpret_cast<const char *>(bounds), sizeof(bounds));
        for (int i = 1; i <= nx; ++i)
            out.write(reinterpret_cast<const char *>(&w[id(i, 1)]),
                      ny * sizeof(double));
        out.close();
        if (!out)
            throw std::runtime_error("Cannot write solution block");
    }
    if (!output.empty()) {
        std::ofstream out(output +
                          (size > 1 ? ".rank" + std::to_string(rank) : "") +
                          ".csv");
        if (!out)
            throw std::runtime_error("Cannot open output file");
        out << "i,j,x,y,u,inside\n" << std::setprecision(17);
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                int gi = sx + i - 1, gj = sy + j - 1;
                double x = ax + gi * hx, y = ay + gj * hy;
                out << gi << ',' << gj << ',' << x << ',' << y << ','
                    << w[id(i, j)] << ','
                    << (y >= 0 && x + y >= 0 && x + 2 * y <= 1) << '\n';
            }
    }
    if (!output.empty() || !binary.empty())
        time.add(Output, write);
    time.cleanup = Clock::now();
    return {it, step, relative, error, converged};
}

int main(int argc, char **argv) {
    return run(argc, argv, solve);
}
