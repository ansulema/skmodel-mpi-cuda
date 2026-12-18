#include "cpu_common.h"

Result solve(const Options &opt, int, int, Timings &time) {
    const int M = opt.m, N = opt.n, maxit = opt.limit;
    const double tol = opt.tol;
    const bool manufactured = opt.manufactured;
    const std::string &output = opt.output, &binary = opt.binary;
    auto allocation = Clock::now();
    double ax = -1.1, bx = 1.1, ay = -.1, by = 1.1, hx = (bx - ax) / M,
           hy = (by - ay) / N, eps = std::pow(std::max(hx, hy), 2);
    const int nx = M - 1, ny = N - 1, sx = 1, sy = 1, stride = ny + 2,
              L = (nx + 2) * stride;
    auto id = [&](int i, int j) { return i * stride + j; };
    std::vector<double> w(L), r(L), z(L), p(L), ap(L), diag(L), rhs(L);
    time.add(Allocate, allocation);
    auto assembly = Clock::now();
    double ix = 1 / (hx * hx), iy = 1 / (hy * hy);
    auto exact = [](double x, double y) { return std::sin(x + y); };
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

    auto sum = [](double x) { return x; };
    auto dot = [&](const std::vector<double> &a,
                   const std::vector<double> &b) -> double {
        auto start = Clock::now();
        double s = 0;
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : s)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++)
                s += a[id(i, j)] * b[id(i, j)];
        time.add(Dot, start);
        return sum(s) * hx * hy;
    };
    auto apply = [&](std::vector<double> &a, std::vector<double> &b) {
        auto op = Clock::now();
#pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                int t = id(i, j);
                b[t] = diag[t] * a[t] -
                       ix * (a[id(i - 1, j)] + a[id(i + 1, j)]) -
                       iy * (a[id(i, j - 1)] + a[id(i, j + 1)]);
            }
        time.add(Operator, op);
    };
    time.add(Init, time.start);
    auto begin = Clock::now();
    r = rhs;
    time.add(CopyRhs, begin);
    auto initial = Clock::now();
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
#pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                int t = id(i, j);
                w[t] += alpha * p[t];
                r[t] -= alpha * ap[t];
            }
        time.add(Update, update);
        step = std::abs(alpha) * std::sqrt(dot(p, p));
        it++;
        auto energy = Clock::now();
        double localJ = 0;
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : localJ)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                int t = id(i, j);
                localJ -= .5 * (rhs[t] + r[t]) * w[t];
            }
        time.add(Functional, energy);
        double nextJ = sum(localJ) * hx * hy;
        bool restart =
            nextJ > functional + 1e-12 * std::max(1., std::abs(functional));
        if (restart) {
            auto rollback = Clock::now();
#pragma omp parallel for collapse(2) schedule(static)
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
#pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                int t = id(i, j);
                z[t] = r[t] / diag[t];
            }
        time.add(Precondition, precondition);
        double next = dot(r, z), beta = next / rho;
        rho = next;
        auto direction = Clock::now();
#pragma omp parallel for collapse(2) schedule(static)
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
    if (!output.empty()) {
        std::ofstream out(output + ".csv");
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
    if (!binary.empty()) {
        std::ofstream out(binary.c_str(), std::ios::binary);
        if (!out)
            throw std::runtime_error("Cannot open binary output");
        out.write(reinterpret_cast<const char *>(w.data()),
                  w.size() * sizeof(double));
        if (!out)
            throw std::runtime_error("Cannot write binary output");
    }
    if (!output.empty() || !binary.empty())
        time.add(Output, write);
    time.cleanup = Clock::now();
    return {it, step, relative, error, converged};
}

int main(int argc, char **argv) {
    return run(argc, argv, solve);
}
