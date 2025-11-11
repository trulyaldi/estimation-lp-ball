#include <iostream>
#include <random>
#include <cmath>
#include <cstdint>
#include <omp.h>

using fp64 = double;

fp64 gamma_func(fp64 x) {
    return std::tgamma(x);
}

fp64 exact_volume(int n, fp64 p, fp64 R) {
    fp64 numerator = std::pow(2.0 * gamma_func(1.0 + 1.0 / p), static_cast<fp64>(n));
    fp64 denominator = gamma_func(1.0 + static_cast<fp64>(n) / p);
    return (numerator / denominator) * std::pow(R, static_cast<fp64>(n));
}

// Monte Carlo estimation with selectable scheduling
fp64 monte_carlo(int n, fp64 p, fp64 R, int64_t N, uint32_t seed, const std::string& sched_type, double &runtime) {
    int64_t hits = 0;
    fp64 start_time = omp_get_wtime();

#pragma omp parallel reduction(+:hits)
    {
        std::mt19937 gen(seed + 1337 * omp_get_thread_num());
        std::uniform_real_distribution<fp64> dist(0.0, 1.0);

        if (sched_type == "static") {
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < N; ++i) {
                fp64 sum = 0.0;
                for (int j = 0; j < n; ++j) {
                    fp64 u = dist(gen);
                    fp64 x = (2.0 * u - 1.0) * R;
                    sum += std::pow(std::abs(x), p);
                }
                if (sum <= std::pow(R, p)) {
                    ++hits;
                }
            }
        } else if (sched_type == "dynamic") {
            #pragma omp for schedule(dynamic)
            for (int64_t i = 0; i < N; ++i) {
                fp64 sum = 0.0;
                for (int j = 0; j < n; ++j) {
                    fp64 u = dist(gen);
                    fp64 x = (2.0 * u - 1.0) * R;
                    sum += std::pow(std::abs(x), p);
                }
                if (sum <= std::pow(R, p)) {
                    ++hits;
                }
            }
        }
    }

    fp64 end_time = omp_get_wtime();
    runtime = end_time - start_time;

    fp64 hypercube_volume = std::pow(2.0 * R, static_cast<fp64>(n));
    return (static_cast<fp64>(hits) / static_cast<fp64>(N)) * hypercube_volume;
}

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " <n> <p> <R> <N> [seed]\n";
        return 1;
    }

    int n = std::stoi(argv[1]);
    fp64 p = std::stod(argv[2]);
    fp64 R = std::stod(argv[3]);
    int64_t N = std::stoll(argv[4]);
    uint32_t seed = 101;  

    if (argc >= 6) {
        seed = static_cast<uint32_t>(std::stoul(argv[5]));
    }

    if (n <= 0 || p <= 0.0 || R <= 0.0 || N <= 0) {
        std::cerr << "Invalid input parameters.\n";
        return 1;
    }

    fp64 exact = exact_volume(n, p, R);

    // Repeat static scheduling 10 times
    double total_runtime_static = 0.0;
    fp64 est_static = 0.0;
    for (int i = 0; i < 10; ++i) {
        double runtime;
        est_static = monte_carlo(n, p, R, N, seed + i, "static", runtime);
        total_runtime_static += runtime;
    }
    double avg_runtime_static = total_runtime_static / 10.0;
    fp64 rel_err_static = std::abs(est_static - exact) / exact;

    // Repeat dynamic scheduling 10 times
    double total_runtime_dynamic = 0.0;
    fp64 est_dynamic = 0.0;
    for (int i = 0; i < 10; ++i) {
        double runtime;
        est_dynamic = monte_carlo(n, p, R, N, seed + i, "dynamic", runtime);
        total_runtime_dynamic += runtime;
    }
    double avg_runtime_dynamic = total_runtime_dynamic / 10.0;
    fp64 rel_err_dynamic = std::abs(est_dynamic - exact) / exact;

    std::cout.precision(17);
    std::cout << "==== Results (n=" << n << ", p=" << p << ", R=" << R << ", N=" << N << ") ====\n";
    std::cout << "Exact Volume: " << exact << "\n\n";

    std::cout << "[Static Scheduling]\n";
    std::cout << "Estimated Volume: " << est_static << "\n";
    std::cout << "Relative Error:   " << rel_err_static << "\n";
    std::cout << "Average Runtime (s): " << avg_runtime_static << "\n\n";

    std::cout << "[Dynamic Scheduling]\n";
    std::cout << "Estimated Volume: " << est_dynamic << "\n";
    std::cout << "Relative Error:   " << rel_err_dynamic << "\n";
    std::cout << "Average Runtime (s): " << avg_runtime_dynamic << "\n";

    return 0;
}
