// Synthetic selection-only test; no router matmul or model execution.
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    constexpr int N = 32, K = 16, samples = 8192;
    using Row = std::array<int, N>;
    using Top = std::array<int, K>;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> scores(-2048, 2048); // includes ties
    std::vector<Row> data(samples);
    for (auto & r : data) for (auto & x : r) x = scores(rng);
    auto select = [](const Row & r, int mode) {
        Row idx;
        std::iota(idx.begin(), idx.end(), 0);
        auto cmp = [&](int a, int b) { return r[a] == r[b] ? a < b : r[a] > r[b]; };
        if (mode == 0) std::sort(idx.begin(), idx.end(), cmp);
        if (mode == 1) std::partial_sort(idx.begin(), idx.begin()+K, idx.end(), cmp);
        if (mode == 2) {
            std::nth_element(idx.begin(), idx.begin()+K, idx.end(), cmp);
            std::sort(idx.begin(), idx.begin()+K, cmp);
        }
        if (mode == 3) {
            // Fixed bitonic network; branchless compare-exchange is possible.
            for (int width = 2; width <= N; width *= 2) for (int stride = width/2; stride; stride /= 2) {
                for (int i = 0; i < N; ++i) {
                    const int j = i ^ stride;
                    if (i < j && (bool(i & width) ? cmp(idx[i], idx[j]) : cmp(idx[j], idx[i])))
                        std::swap(idx[i], idx[j]);
                }
            }
        }
        Top top;
        std::copy_n(idx.begin(), K, top.begin());
        return top;
    };
    const char * names[] = {"sort", "partial_sort", "nth_then_sort", "scalar_bitonic"};
    for (int m = 0; m < 4; ++m) for (const auto & r : data)
        if (select(r, 0) != select(r, m)) throw std::runtime_error("top-k mismatch");
    for (int rep = 0; rep < 7; ++rep) for (int step = 0; step < 4; ++step) {
        int m = (rep+step)%4;
        uint64_t sum = 0;
        const auto start = std::chrono::steady_clock::now();
        for (int batch = 0; batch < 16; ++batch) for (const auto & r : data) {
            const auto top = select(r, m);
            for (int id : top) sum += id;
        }
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now()-start).count()/(16*samples);
        std::cout << "{\"mode\":\"" << names[m] << "\",\"rep\":" << rep << ",\"ns_per_row\":" << ns
                  << ",\"checksum\":" << sum << "}\n";
    }
}
