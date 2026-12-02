#include <hip/hip_runtime.h>
#include <stdint.h>

struct Atom { uint16_t a[16], b[16]; float c; };
struct Result { uint32_t bits, folded; };
static_assert(sizeof(Atom) == 68 && sizeof(Result) == 8);

#if defined(ARITH_DRIVER) || !defined(__HIP_DEVICE_COMPILE__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(rc));
        std::exit(1);
    }
}

// Read one binary batch. Load the exact code object that the checker disassembled.
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    const char* target = argv[3];
    if ((std::strcmp(target, "gfx1151") && std::strcmp(target, "gfx1201")) || prop.warpSize != 32 ||
        std::strcspn(prop.gcnArchName, ":") != std::strlen(target) || std::strncmp(prop.gcnArchName, target, std::strlen(target))) {
        std::fprintf(stderr, "live probe requires %s wave32, got %s wave%d\n", target, prop.gcnArchName, prop.warpSize);
        return 1;
    }
    check(hipSetDevice(0));
    hipModule_t module;
    hipFunction_t kernel;
    check(hipModuleLoad(&module, argv[1]));
    check(hipModuleGetFunction(&kernel, module, argv[2]));
    uint32_t size;
    if (std::fread(&size, sizeof(size), 1, stdin) != 1 || !size) return 2;
    std::vector<Atom> atoms(size);
    std::vector<Result> result(size);
    if (std::fread(atoms.data(), sizeof(Atom), size, stdin) != size) return 2;
    Atom* input;
    Result* output;
    check(hipMalloc(&input, size * sizeof(Atom)));
    check(hipMalloc(&output, size * sizeof(Result)));
    check(hipMemcpy(input, atoms.data(), size * sizeof(Atom), hipMemcpyHostToDevice));
    void* args[] = {&input, &output};
    check(hipModuleLaunchKernel(kernel, size, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
    check(hipMemcpy(result.data(), output, size * sizeof(Result), hipMemcpyDeviceToHost));
    check(hipFree(output));
    check(hipFree(input));
    check(hipModuleUnload(module));
    std::printf("%s\n%s\n%d\n", prop.gcnArchName, prop.name, prop.warpSize);
    return std::fwrite(result.data(), sizeof(Result), size, stdout) == size ? 0 : 1;
}
#else
#include "rdna_quant.cuh"
#ifdef ARITH_TORCH_TYPES
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
using ProbeBF16 = c10::BFloat16;
using ProbeFP16 = c10::Half;
#else
#include <hip/hip_bfloat16.h>
using ProbeBF16 = hip_bfloat16;
using ProbeFP16 = _Float16;
#endif

using namespace tessera::rdna;
namespace tessera::rdna {
template __global__ void rdna_fp8_per_token_dynamic_kernel(const ProbeBF16*, uint8_t*, float*, int64_t);
template __global__ void rdna_fp8_per_token_dynamic_kernel(const ProbeFP16*, uint8_t*, float*, int64_t);
template __global__ void rdna_e2m1_group16_ue4m3_static_kernel(const ProbeBF16*, uint8_t*, uint8_t*, int64_t, float);
template __global__ void rdna_e2m1_group16_ue4m3_static_kernel(const ProbeFP16*, uint8_t*, uint8_t*, int64_t, float);
}

#if defined(__HIP_DEVICE_COMPILE__)
enum class Op { fp8, f16, bf16, fold };

template<Op op>
__device__ __forceinline__ void atom(const Atom& x, Result* out) {
    int lane = threadIdx.x;
    F32Fragment d{};
    for (int e = 0; e < 8; ++e) d[e] = x.c;
    uint16_t folded = 0;
    if constexpr (op == Op::fp8) {
#if defined(TESSERA_RDNA_GFX12)
        uint64_t a = 0, b = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int k = wmma_k_fp8(lane, e);
            a |= uint64_t(x.a[k]) << (8 * e);
            b |= uint64_t(x.b[k]) << (8 * e);
        }
        d = wmma_f32_fp8(a, b, d);
#endif
    } else if constexpr (op == Op::bf16) {
        Bf16Fragment a{}, b{};
#pragma unroll
        for (int e = 0; e < Wmma::input_elements; ++e) {
            int k = Wmma::wmma_k_bf16(lane, e);
            a[e] = x.a[k]; b[e] = x.b[k];
        }
        d = wmma_f32_bf16(a, b, d);
    } else {
        Fp16Fragment a{}, b{};
        if constexpr (op == Op::fold) {
            auto nibble = __builtin_bit_cast(_Float16, e2m1_to_fp16_bits(x.a[0]));
            auto scale = __builtin_bit_cast(_Float16, e4m3fn_to_fp16_bits(x.b[0]));
            folded = __builtin_bit_cast(uint16_t, (_Float16)(nibble * scale));
        }
#pragma unroll
        for (int e = 0; e < Wmma::input_elements; ++e) {
            int k = Wmma::wmma_k_fp16(lane, e);
            if constexpr (op == Op::fold) {
                a[e] = k == 0 ? __builtin_bit_cast(_Float16, folded) : (_Float16)0;
                b[e] = k == 0;
            } else {
                a[e] = __builtin_bit_cast(_Float16, x.a[k]);
                b[e] = __builtin_bit_cast(_Float16, x.b[k]);
            }
        }
        d = wmma_f32_fp16(a, b, d);
    }
    uint32_t word = __builtin_bit_cast(uint32_t, float(d[0]));
    // All lanes must consume WMMA before the compiler narrows EXEC for the store.
    asm volatile("" : "+v"(word));
    if (!lane) out[blockIdx.x] = {word, folded};
}

#define PROBE(name, op) extern "C" __global__ void name(const Atom* input, Result* out) { atom<Op::op>(input[blockIdx.x], out); }
PROBE(f16, f16)
PROBE(bf16, bf16)
PROBE(folded_f16, fold)
#if defined(TESSERA_RDNA_GFX12)
PROBE(fp8_fp8, fp8)
#endif
#endif
#endif
