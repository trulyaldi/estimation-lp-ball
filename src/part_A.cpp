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

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " <n> <p> <R> <N> [seed]\n";
        return 1;
    }

    int n = std::stoi(argv[1]);
    fp64 p = std::stod(argv[2]);
    fp64 R = std::stod(argv[3]);
    int64_t N = std::stoll(argv[4]);

    // Default seed
    uint32_t seed = 101;
    if (argc >= 6) {
        seed = static_cast<uint32_t>(std::stoul(argv[5]));
    }

    if (n <= 0 || p <= 0.0 || R <= 0.0 || N <= 0) {
        std::cerr << "Invalid input parameters.\n";
        return 1;
    }

    std::mt19937 gen(seed);
    std::uniform_real_distribution<fp64> dist(0.0, 1.0);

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
    fp64 exact = exact_volume(n, p, R);
    fp64 relative_error = std::abs(estimated_volume - exact) / exact;

    std::cout.precision(17);
    std::cout << "Estimated Volume: " << estimated_volume << "\n";
    std::cout << "Exact Volume:     " << exact << "\n";
    std::cout << "Relative Error:   " << relative_error << "\n";
    std::cout << "Runtime (s):      " << (end_time - start_time) << "\n";

    return 0;
}
