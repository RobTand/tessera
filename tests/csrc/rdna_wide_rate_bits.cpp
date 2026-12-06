// Usage: rdna_wide_rate_bits <rate 9..14> < words. Reads one 64-row tile of one rate-R slot (32 * R
// dwords, dword d of lane l at index 32 * d + l) and prints every lane's eight codes of each wave,
// through the kernel's own wide-rate reader, in [lane][wave][column] order.
#include "rdna_regdirect_bf16.cuh"

#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <utility>
#include <vector>

namespace bf16 = tessera::rdna::regdirect_bf16;

template<int R>
void print_codes(const std::vector<uint32_t>& words) {
    for (int lane = 0; lane < 32; ++lane)
        for (int wave = 0; wave < 4; ++wave) {
            auto bits = bf16::wide_wire_bits<R>(words.data() + (wave * (8 * R) / 32) * 32 + lane, wave);
            bf16::for_each_field([&](auto tag) {
                std::printf("%u ", bf16::wide_field<R, decltype(tag)::value>(bits));
            }, std::make_integer_sequence<int, 8>{});
        }
    std::printf("\n");
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const int rate = std::atoi(argv[1]);
    std::vector<uint32_t> words(32 * size_t(rate > 0 ? rate : 0));
    for (auto& w : words)
        if (std::scanf("%u", &w) != 1) return 3;
    switch (rate) {
        case 9: print_codes<9>(words); break;
        case 10: print_codes<10>(words); break;
        case 11: print_codes<11>(words); break;
        case 12: print_codes<12>(words); break;
        case 13: print_codes<13>(words); break;
        case 14: print_codes<14>(words); break;
        default: return 4;
    }
    return 0;
}
