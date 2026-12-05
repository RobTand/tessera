// Usage: rdna_topk_route_qwen4 <experts> <top_k> <max_tokens>. For every token count, the fused
// router fits the 64 KiB workgroup LDS or yields (waves == 0) to the split path, whose route_pack
// cursor rows fit too. Prints the fused/split boundary and PASS.
#include "rdna_regdirect_common.cuh"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    using namespace tessera::rdna;
    if (argc != 4) return 2;
    const int experts = std::atoi(argv[1]), top_k = std::atoi(argv[2]), max_tokens = std::atoi(argv[3]);
    const int bins = experts + 1;
    if (experts < 1 || experts > route_max_experts || top_k < 1 || top_k > route_max_top_k || top_k > experts)
        return std::puts("FAIL arguments"), 1;
    int64_t last_fused = 0;
    for (int64_t tokens = 1; tokens <= max_tokens; ++tokens) {
        const int64_t routes = tokens * top_k;
        const int waves = topk_route_waves(tokens, routes, bins);
        if (waves > 0) {
            if (waves > route_max_waves || waves > tokens || topk_route_lds_bytes(waves, routes, bins) > route_lds_bytes)
                return std::printf("FAIL fused tokens=%lld waves=%d\n", (long long)tokens, waves), 1;
            if (last_fused != tokens - 1)
                return std::printf("FAIL fused after split at tokens=%lld\n", (long long)tokens), 1;
            last_fused = tokens;
            continue;
        }
        const int split = route_waves(routes, bins);
        if (split < 1 || split > route_max_waves || int64_t(4) * split * bins > route_lds_bytes ||
            route_segment(routes, split) * split < routes)
            return std::printf("FAIL split tokens=%lld waves=%d\n", (long long)tokens, split), 1;
    }
    std::printf("fused_tokens_max=%lld\nPASS\n", (long long)last_fused);
    return 0;
}
