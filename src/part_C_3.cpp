#include <iostream>
#include <fstream>
#include <random>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <iomanip>  


using fp64 = double;

fp64 gamma_func(fp64 x) {
    return std::tgamma(x);
}


fp64 exact_volume(int n, fp64 p, fp64 R) {
    fp64 numerator = std::pow(2.0 * gamma_func(1.0 + 1.0 / p), static_cast<fp64>(n));
    fp64 denominator = gamma_func(1.0 + static_cast<fp64>(n) / p);
    return (numerator / denominator) * std::pow(R, static_cast<fp64>(n));
}

int main() {
    const fp64 R = 1.0;
    const fp64 p = 2.0;
    const int64_t N = 102400000;   // fixed sample size
    const uint32_t seed = 101;

    std::ofstream fout("results_3.txt");
    if (!fout) {
        std::cerr << "Error: could not open results_3.txt for writing.\n";
        return 1;
    }

    fout.precision(17);
    fout << "n, exact_volume, estimated_volume, relative_error, stderr\n";

    for (int n = 2; n <= 10; ++n) {
        int64_t hits = 0;

        double start_time = omp_get_wtime();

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

        double end_time = omp_get_wtime();

        fp64 hypercube_volume = std::pow(2.0 * R, static_cast<fp64>(n));
        fp64 estimated_volume = (static_cast<fp64>(hits) / static_cast<fp64>(N)) * hypercube_volume;
        fp64 exact = exact_volume(n, p, R);
        fp64 relative_error = std::abs(estimated_volume - exact) / exact;

        // Binomial std error
        fp64 p_hat = static_cast<fp64>(hits) / static_cast<fp64>(N);
        fp64 stderr = hypercube_volume * std::sqrt(p_hat * (1.0 - p_hat) / N);

        fout << n << ", "
            << std::fixed << std::setprecision(9) << exact << ", "
            << std::fixed << std::setprecision(9) << estimated_volume << ", "
            << std::scientific << std::setprecision(9) << relative_error << ", "
            << stderr << "\n";

        std::cout << "n=" << n
                << "  exact=" << std::fixed << std::setprecision(9) << exact
                << "  estimated=" << std::fixed << std::setprecision(9) << estimated_volume
                << "  rel_error=" << std::scientific << std::setprecision(9) << relative_error
                << "  stderr=" << stderr
                << "  runtime=" << (end_time - start_time) << " s\n";

    }

    fout.close();
    return 0;
}
