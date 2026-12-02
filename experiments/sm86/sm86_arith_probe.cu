#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CUDA(call) do { cudaError_t status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); std::exit(1); \
} } while (0)

enum Kind { F16, BF16, TF32 };
constexpr const char* names[] = {"f16", "bf16", "tf32"};

template<Kind kind>
__device__ void mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
#define MMA(types, shape) asm volatile("mma.sync.aligned." shape ".row.col.f32." types ".f32 " \
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) \
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
    if constexpr (kind == F16) { MMA("f16.f16", "m16n8k16"); }
    if constexpr (kind == BF16) { MMA("bf16.bf16", "m16n8k16"); }
    if constexpr (kind == TF32) { MMA("tf32.tf32", "m16n8k8"); }
#undef MMA
}

template<Kind kind, int chains>
__global__ void peak(float* out, unsigned bits, int loops) {
    unsigned a[4] = {bits, bits, bits, bits}, b[2] = {bits, bits};
    float d[chains][4] = {};
    for (int i = 0; i < loops; ++i) {
        #pragma unroll
        for (int c = 0; c < chains; ++c) mma<kind>(d[c], a, b);
    }
    float sum = 0;
    for (auto& chain : d) for (float x : chain) sum += x;
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

template<class Launch>
float median_ms(void* out, Launch launch) {
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    float times[7];
    for (int sample = -1; sample < 7; ++sample) {
        CUDA(cudaMemset(out, 0xff, sizeof(float)));
        CUDA(cudaEventRecord(start));
        launch();
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        if (sample >= 0) CUDA(cudaEventElapsedTime(&times[sample], start, stop));
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    std::sort(times, times + 7);
    return times[3];
}

template<Kind kind, int chains>
void measure_mma(float* out, int sms) {
    constexpr int threads = 256, loops = 2048 / chains, k = kind == TF32 ? 8 : 16;
    const unsigned one = kind == F16 ? 0x3c003c00 : kind == BF16 ? 0x3f803f80 : 0x3f800000;
    for (int per_sm : {1, 2, 4}) {
        const int blocks = per_sm * sms;
        float ms = median_ms(out, [&] { peak<kind, chains><<<blocks, threads>>>(out, one, loops); });
        float check;
        CUDA(cudaMemcpy(&check, out, sizeof(float), cudaMemcpyDeviceToHost));
        if (check != chains * loops * k * 4) std::exit(2);
        double ops = 2. * 16 * 8 * k * (threads / 32) * blocks * chains * loops;
        std::printf("{\"mma\":\"%s\",\"chains\":%d,\"blocks\":%d,\"ms\":%.7g,\"tflops\":%.7g}\n",
                    names[kind], chains, blocks, ms, ops / (ms * 1e9));
    }
}

__global__ void fill(unsigned* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned v = (i ^ (i >> 16)) * 0x85ebca6bu;
        p[i] = (v ^ (v >> 13)) * 0xc2b2ae35u;
    }
}

__global__ void read_vectors(const uint4* p, int n, unsigned* out) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned sum = 0;
    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        uint4 v = __ldg(p + i);
        sum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    out[tid] = sum;
}

struct Products { float a[16], b[16], c; };

template<Kind kind>
__device__ unsigned pair(const float* x) {
    auto bits = [](float v) -> unsigned {
        if constexpr (kind == BF16) return __bfloat16_as_ushort(__float2bfloat16_rn(v));
        return __half_as_ushort(__float2half_rn(v));
    };
    return bits(x[0]) | (bits(x[1]) << 16);
}

template<Kind kind>
__global__ void arithmetic(Products p, float* out) {
    // Repeat the same dot in every row and column of one warp's tile.
    int k = 2 * (threadIdx.x % 4);
    unsigned lo = pair<kind>(p.a + k), hi = pair<kind>(p.a + k + 8);
    unsigned a[4] = {lo, lo, hi, hi}, b[2] = {pair<kind>(p.b + k), pair<kind>(p.b + k + 8)};
    float d[4] = {p.c, p.c, p.c, p.c};
    mma<kind>(d, a, b);
    if (!threadIdx.x) *out = d[0];
}

int gpu_used_mib() {
    FILE* pipe = popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", "r");
    int used = -1;
    if (!pipe || std::fscanf(pipe, "%d", &used) != 1 || pclose(pipe) != 0) std::exit(1);
    return used;
}

int main() {
    cudaDeviceProp p;
    CUDA(cudaGetDeviceProperties(&p, 0));
    if (p.major != 8 || p.minor != 6) { std::fprintf(stderr, "expected sm_86\n"); return 1; }
    int driver, runtime;
    CUDA(cudaDriverGetVersion(&driver));
    CUDA(cudaRuntimeGetVersion(&runtime));
    std::printf("{\"sms\":%d,\"optin_bytes\":%zu,\"l2_bytes\":%d,\"driver_api\":%d,\"runtime\":%d}\n",
                p.multiProcessorCount, p.sharedMemPerBlockOptin, p.l2CacheSize, driver, runtime);
    constexpr int bytes = 256 << 20;
    const int blocks = p.multiProcessorCount * 8, threads = 256;
    unsigned *buffer, *scratch;
    CUDA(cudaMalloc(&scratch, blocks * threads * sizeof(*scratch)));
    if (gpu_used_mib() + (bytes >> 20) >= 512) {
        std::fprintf(stderr, "256 MiB buffer would exceed the 512 MiB probe limit\n");
        return 1;
    }
    CUDA(cudaMalloc(&buffer, bytes));
    std::printf("{\"bandwidth_gpu_used_mib\":%d}\n", gpu_used_mib());
    CUDA(cudaMemset(buffer, 0xff, sizeof(*buffer)));
    fill<<<blocks, threads>>>(buffer, bytes / 4);
    CUDA(cudaGetLastError());
    float read_ms = median_ms(scratch, [&] {
        read_vectors<<<blocks, threads>>>(reinterpret_cast<uint4*>(buffer), bytes / 16, scratch);
    });
    auto* dest = buffer + bytes / 8;
    float copy_ms = median_ms(dest, [&] {
        CUDA(cudaMemcpyAsync(dest, buffer, bytes / 2, cudaMemcpyDeviceToDevice));
    });
    std::printf("{\"buffer_bytes\":%d,\"read_ms\":%.7g,\"copy_ms\":%.7g}\n", bytes, read_ms, copy_ms);
    CUDA(cudaFree(buffer));
    float* out = reinterpret_cast<float*>(scratch);
    measure_mma<F16, 4>(out, p.multiProcessorCount); measure_mma<F16, 8>(out, p.multiProcessorCount);
    measure_mma<BF16, 4>(out, p.multiProcessorCount); measure_mma<BF16, 8>(out, p.multiProcessorCount);
    measure_mma<TF32, 4>(out, p.multiProcessorCount); measure_mma<TF32, 8>(out, p.multiProcessorCount);

    // Input rows carry a name, C, and up to 16 pairs of exact operands.
    char name[80];
    Products prod{};
    int n;
    while (std::scanf("%79s %f %d", name, &prod.c, &n) == 3) {
        if (n < 0 || n > 16) return 1;
        for (int i = 0; i < n; ++i) if (std::scanf("%f %f", &prod.a[i], &prod.b[i]) != 2) return 1;
        for (Kind kind : {F16, BF16}) {
            CUDA(cudaMemset(out, 0xff, sizeof(float)));
            if (kind == F16) arithmetic<F16><<<1,32>>>(prod, out);
            else arithmetic<BF16><<<1,32>>>(prod, out);
            CUDA(cudaGetLastError());
            float result;
            CUDA(cudaMemcpy(&result, out, sizeof(float), cudaMemcpyDeviceToHost));
            if (!std::isfinite(result)) {
                std::fprintf(stderr, "nonfinite %s result for %s\n", names[kind], name);
                return 2;
            }
            std::printf("{\"case\":\"%s\",\"kind\":\"%s\",\"result\":%.17g}\n", name, names[kind], result);
        }
        prod = {};
    }
    CUDA(cudaFree(scratch));
}
