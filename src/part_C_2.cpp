#include <iostream>
#include <fstream>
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

// Monte Carlo with specified thread count
fp64 run_experiment(int n, fp64 p, fp64 R, int64_t N, uint32_t seed, int threads, fp64 &relative_error) {
    int64_t hits = 0;
    omp_set_num_threads(threads);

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
    fp64 estimated_volume = (static_cast<fp64>(hits) / static_cast<fp64>(N)) * hypercube_volume;
    fp64 exact = exact_volume(n, p, R);
    relative_error = std::abs(estimated_volume - exact) / exact;

    return end_time - start_time;
}

int main(int argc, char* argv[]) {
    // Fixed setup
    int n = 10;
    fp64 p = 4.0;
    fp64 R = 1.0;
    int64_t N = 102400000;   
    uint32_t seed = (argc >= 2) ? static_cast<uint32_t>(std::stoul(argv[1])) : 101;

    int max_threads = omp_get_max_threads();

    std::ofstream fout("results_2.txt");
    fout << "#threads runtime(s) speedup efficiency relative_error\n";

    fp64 relative_error;
    fp64 T1 = run_experiment(n, p, R, N, seed, 1, relative_error); 

    fout << 1 << " " << T1 << " " << 1.0 << " " << 1.0 << " " << relative_error << "\n";
    std::cout << "Threads=1 runtime=" << T1 << "s\n";

    for (int m = 2; m <= max_threads; ++m) {
        fp64 rel_err;
        fp64 Tm = run_experiment(n, p, R, N, seed, m, rel_err);
        fp64 speedup = T1 / Tm;
        fp64 efficiency = speedup / m;
        fout << m << " " << Tm << " " << speedup << " " << efficiency << " " << rel_err << "\n";
        std::cout << "Threads=" << m << " runtime=" << Tm
                  << " speedup=" << speedup
                  << " efficiency=" << efficiency << "\n";
    }

    fout.close();
    std::cout << "Results written to results_2.txt\n";
    return 0;
}
