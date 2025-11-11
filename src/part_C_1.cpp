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

int main(int argc, char* argv[]) {
    int n = 10;       // dimension
    fp64 p = 4.0;     // p-norm
    fp64 R = 1.0;     // radius

    // Ns to test
    std::vector<int64_t> Ns = {100000, 200000, 400000, 800000, 1600000, 3200000, 6400000, 12800000, 25600000, 51200000, 102400000};

    // Seed
    uint32_t seed = 101;
    if (argc >= 2) {
        seed = static_cast<uint32_t>(std::stoul(argv[1]));
    }

    std::mt19937 gen(seed);
    std::uniform_real_distribution<fp64> dist(0.0, 1.0);

    fp64 exact = exact_volume(n, p, R);

    std::ofstream outfile("results.txt");
    if (!outfile.is_open()) {
        std::cerr << "Error opening results.txt\n";
        return 1;
    }

    outfile << "N relative_error\n";

    for (auto N : Ns) {
        int64_t hits = 0;
        fp64 start_time = omp_get_wtime();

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

        fp64 end_time = omp_get_wtime();

        fp64 hypercube_volume = std::pow(2.0 * R, static_cast<fp64>(n));
        fp64 estimated_volume = (static_cast<fp64>(hits) / static_cast<fp64>(N)) * hypercube_volume;
        fp64 relative_error = std::abs(estimated_volume - exact) / exact;

        std::cout << "N = " << N
                  << " | Relative Error = " << relative_error
                  << " | Runtime = " << (end_time - start_time) << "s\n";

        outfile << N << " " << relative_error << "\n";
    }

    outfile.close();
    return 0;
}

