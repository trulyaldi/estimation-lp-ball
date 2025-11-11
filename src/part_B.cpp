// parallel_static.cpp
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

// single run (static scheduling)
fp64 run_once(int n, fp64 p, fp64 R, int64_t N, uint32_t seed,
              fp64 &estimated_volume, fp64 &relative_error)
{
    int64_t hits = 0;
    fp64 start_time = omp_get_wtime();

#pragma omp parallel reduction(+:hits)
    {
        std::mt19937 gen(seed + 1337 * omp_get_thread_num());
        std::uniform_real_distribution<fp64> dist(0.0, 1.0);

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
    }

    fp64 end_time = omp_get_wtime();

    fp64 hypercube_volume = std::pow(2.0 * R, static_cast<fp64>(n));
    estimated_volume = (static_cast<fp64>(hits) / static_cast<fp64>(N)) * hypercube_volume;
    fp64 exact = exact_volume(n, p, R);
    relative_error = std::abs(estimated_volume - exact) / exact;

    return (end_time - start_time);
}

// average over several runs
void run_experiment(int n, fp64 p, fp64 R, int64_t N,
                    uint32_t seed, int repeats = 10)
{
    double total_runtime = 0.0;
    fp64 est = 0.0, rel_err = 0.0;

    for (int i = 0; i < repeats; ++i) {
        fp64 est_tmp, err_tmp;
        total_runtime += run_once(n, p, R, N, seed + i, est_tmp, err_tmp);
        est = est_tmp;
        rel_err = err_tmp;
    }

    double avg_runtime = total_runtime / static_cast<double>(repeats);
    fp64 exact = exact_volume(n, p, R);

    int threads = omp_get_max_threads();

    // Print a clean, machine-parsable block
    std::cout.precision(17);
    std::cout << "Threads:          " << threads << "\n";
    std::cout << "Estimated Volume: " << est << "\n";
    std::cout << "Exact Volume:     " << exact << "\n";
    std::cout << "Relative Error:   " << rel_err << "\n";
    std::cout << "Avg Runtime (s):  " << avg_runtime << "\n";
    std::cout << "-----------------------------------\n";
}

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <n> <p> <R> <N> [seed] [repeats]\n";
        return 1;
    }

    int n = std::stoi(argv[1]);
    fp64 p = std::stod(argv[2]);
    fp64 R = std::stod(argv[3]);
    int64_t N = std::stoll(argv[4]);
    uint32_t seed = 101;
    int repeats = 10;

    if (argc >= 6) seed = static_cast<uint32_t>(std::stoul(argv[5]));
    if (argc >= 7) repeats = std::stoi(argv[6]);

    if (n <= 0 || p <= 0.0 || R <= 0.0 || N <= 0) {
        std::cerr << "Invalid input parameters.\n";
        return 1;
    }

    run_experiment(n, p, R, N, seed, repeats);

    return 0;
}
