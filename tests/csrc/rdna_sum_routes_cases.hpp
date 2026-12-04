// Token-sum cases shared by the three register-direct tests. Include after Buffer, check, equal,
// bf16 and f32 are defined. The expectation is a host loop in the documented order, so every
// vector width is held to the scalar definition bit for bit.
#pragma once
#include <vector>

namespace sum_cases {
using tessera::rdna::launch_threads;

// Signed zeros, +-inf, NaNs with payloads, subnormals, and values that round differently as sums.
static const uint16_t special[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x7f80, 0xff80,
                                   0x7fc1, 0xffc1, 0x7f7f, 0xff7f, 0x3f80, 0xbf80, 0x4b80, 0xcb80};

static uint16_t cell(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state >> 28 == 0 ? special[(state >> 8) % (sizeof(special) / sizeof(*special))]
                            : bf16(float(int((state >> 8) % 4001) - 2000) * 0.0078125f);
}

template<int V> static void one_block(const uint16_t* r, const uint16_t* s, uint16_t* o, int tokens, int top_k, int width) {
    hipLaunchKernelGGL(tessera::rdna::sum_routes_kernel<V>, dim3(1), dim3(launch_threads), 0, nullptr, r, s, o,
                       tokens, top_k, width, tessera::rdna::sum_routes_chunks(width, V));
    check(hipGetLastError());
}

// V = 0 launches through sum_routes. Otherwise it launches sum_routes_kernel<V> on one block.
static void run(const char* label, int tokens, int top_k, int width, bool add, int routed_at, int shared_at,
                int out_at, int V) {
    uint32_t state = uint32_t(tokens * 131 + top_k * 17 + width);
    std::vector<uint16_t> routed(routed_at + size_t(tokens) * top_k * width), shared(shared_at + size_t(tokens) * width);
    for (auto& x : routed) x = cell(state);
    for (auto& x : shared) x = cell(state);
    std::vector<uint16_t> want(out_at + size_t(tokens) * width, 0xdead);
    for (int t = 0; t < tokens; ++t) for (int c = 0; c < width; ++c) {
        float acc = 0.f;
        for (int j = 0; j < top_k; ++j) acc += f32(routed[routed_at + (size_t(t) * top_k + j) * width + c]);
        uint16_t sum = bf16(acc);
        want[out_at + size_t(t) * width + c] = add ? bf16(f32(shared[shared_at + size_t(t) * width + c]) + f32(sum)) : sum;
    }
    Buffer<uint16_t> r(routed), s(shared), o(std::vector<uint16_t>(want.size(), 0xdead));
    const uint16_t* sp = add ? s.ptr + shared_at : nullptr;
    if (!V) {
        int picked = tessera::rdna::sum_routes_vec_width(width, uintptr_t(r.ptr + routed_at), uintptr_t(sp),
                                                         uintptr_t(o.ptr + out_at));
        int expect = width % 8 == 0 && (routed_at | (add ? shared_at : 0) | out_at) % 8 == 0 ? 8
                     : width % 4 == 0 && (routed_at | (add ? shared_at : 0) | out_at) % 4 == 0 ? 4 : 1;
        if (picked != expect) { std::fprintf(stderr, "%s vec width %d expected %d\n", label, picked, expect); std::exit(1); }
        check(tessera::rdna::sum_routes(r.ptr + routed_at, sp, o.ptr + out_at, tokens, top_k, width, nullptr));
    } else {
        const uint16_t* rp = r.ptr + routed_at;
        if (V == 8) one_block<8>(rp, sp, o.ptr + out_at, tokens, top_k, width);
        else if (V == 4) one_block<4>(rp, sp, o.ptr + out_at, tokens, top_k, width);
        else one_block<1>(rp, sp, o.ptr + out_at, tokens, top_k, width);
    }
    equal(label, o.read(), want);
}

static void all() {
    // Fixed vectors from the scalar days: sums that round differently before and after the shared add.
    const std::vector<uint16_t> routed{bf16(1.f), bf16(16777216.f), bf16(1.f/256), bf16(1.f), 0, bf16(-16777216.f)};
    Buffer<uint16_t> r(routed), s({bf16(-1.f), bf16(2.f)}), o({0xdead, 0xdead});
    check(tessera::rdna::sum_routes(r.ptr, nullptr, o.ptr, 1, 3, 2, nullptr));
    equal("token_sum", o.read(), {bf16(1.f), bf16(0.f)});
    check(tessera::rdna::sum_routes(r.ptr, s.ptr, o.ptr, 1, 3, 2, nullptr));
    equal("token_sum_shared", o.read(), {bf16(0.f), bf16(2.f)});

    for (bool add : {false, true}) {
        run("sum_v8_aligned", 32, 4, 2048, add, 0, 0, 0, 0);
        run("sum_v8_odd_tail_tokens", 5, 8, 520, add, 0, 0, 0, 0);
        run("sum_v4_width", 3, 4, 12, add, 0, 0, 0, 0);
        run("sum_v4_misaligned_16", 3, 4, 2048, add, 4, 0, 0, 0);
        run("sum_v4_misaligned_shared", 3, 4, 2048, add, 0, 4, 0, 0);
        run("sum_v4_misaligned_out", 3, 4, 2048, add, 0, 0, 4, 0);
        run("sum_v1_misaligned_routed", 3, 4, 2048, add, 1, 0, 0, 0);
        run("sum_v1_misaligned_shared", 3, 4, 2048, add, 0, 2, 0, 0);
        run("sum_v1_misaligned_out", 3, 4, 2048, add, 0, 0, 6, 0);
        run("sum_v1_width3", 5, 3, 3, add, 0, 0, 0, 0);
        run("sum_v1_width7", 5, 3, 7, add, 0, 0, 0, 0);
        run("sum_v1_width130", 3, 2, 130, add, 0, 0, 0, 0);
        run("sum_top_k1", 7, 1, 64, add, 0, 0, 0, 0);
        // One block walks every (token, chunk) of each vector width.
        run("sum_grid_stride_v8", 3, 2, 2056, add, 0, 0, 0, 8);
        run("sum_grid_stride_v4", 3, 2, 1028, add, 0, 0, 0, 4);
        run("sum_grid_stride_v1", 3, 2, 130, add, 0, 0, 0, 1);
    }
    // Nothing to sum: no launch, no write, no error.
    Buffer<uint16_t> keep({0xdead});
    check(tessera::rdna::sum_routes(keep.ptr, nullptr, keep.ptr, 0, 4, 8, nullptr));
    check(tessera::rdna::sum_routes(keep.ptr, nullptr, keep.ptr, 4, 4, 0, nullptr));
    equal("sum_empty_untouched", keep.read(), {0xdead});
}
}  // namespace sum_cases
