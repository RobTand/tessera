// MCW1 v1.4 register-only GPU row gather kernel (CUDA sm_80+ & ROCm HIP gfx1151/gfx1201).
// One thread per E8 block (256 threads per 2048-weight tile; rounded to wave32/warp for D < 2048).
// Zero LUT, zero shared memory/LDS, zero register spills, zero host-device sync (graph-capture safe).
#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <torch/csrc/utils/pybind.h>
#else
#include <cuda_runtime.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#endif

#include <cstdint>
#include "mcw1_block.cuh"

namespace {

constexpr int MCW1_TILE_BLOCKS = 256;
constexpr int MCW1_K_MIN = 1;
constexpr int MCW1_K_MAX = 8;
constexpr int64_t MCW1_GUARD_BYTES = 16;

struct Mcw1Params {
    const uint8_t* __restrict__ labels;
    const uint16_t* __restrict__ scales;
    const uint32_t* __restrict__ hdr;
    const uint8_t* __restrict__ blob;
    const void* __restrict__ ids;
    uint16_t* __restrict__ out;
    int64_t rows;
    int64_t split_row;
    int64_t stride_hot;
    int64_t stride_cold;
    int64_t cold_label_offset;
    int64_t tokens;
    int32_t cols;
    int32_t nb;
    int32_t ntile;
    int32_t k_hot;
    int32_t k_cold;
};

template <bool HAS_CARRY, bool ID64>
__global__ __launch_bounds__(256) void mcw1_gather_kernel(const Mcw1Params p) {
    const int tile = (int)blockIdx.y;
    const int b = (int)threadIdx.x;
    const int blk = MCW1_TILE_BLOCKS * tile + b;
    if (blk >= p.nb) return;

    const int nbt = (p.nb - MCW1_TILE_BLOCKS * tile < MCW1_TILE_BLOCKS)
        ? (p.nb - MCW1_TILE_BLOCKS * tile)
        : MCW1_TILE_BLOCKS;
    const int words = (nbt + 31) >> 5;

    for (int64_t tok = (int64_t)blockIdx.x; tok < p.tokens; tok += (int64_t)gridDim.x) {
        const int64_t row = ID64
            ? reinterpret_cast<const int64_t*>(p.ids)[tok]
            : (int64_t)reinterpret_cast<const int32_t*>(p.ids)[tok];
        uint16_t* o = p.out + tok * (int64_t)p.cols + (int64_t)(8 * blk);

        if (row < 0 || row >= p.rows) {
            uint4 zero{0u, 0u, 0u, 0u};
            *reinterpret_cast<uint4*>(o) = zero;
            continue;
        }

        // Uniform single-band sets split_row == 0, k_cold == k, cold_label_offset == 0.
        // 2-band mixed-k is 100% block-uniform because all threads in a block share `row`.
        const bool is_hot = (p.split_row > 0) && (row < p.split_row);
        const int k = is_hot ? p.k_hot : p.k_cold;
        const uint8_t* row_labels = is_hot
            ? (p.labels + row * p.stride_hot)
            : (p.labels + p.cold_label_offset + (row - p.split_row) * p.stride_cold);

        const uint32_t L = mcw1_extract_label(row_labels, blk, k);
        int32_t n[8];
        mcw1_decode(L, k, n);

        if constexpr (HAS_CARRY) {
            const uint64_t tile_idx = (uint64_t)row * (uint64_t)p.ntile + (uint64_t)tile;
            // v1.3: u32 4-byte word offsets lift carry-blob capacity to 16 GiB.
            const uint64_t a = (uint64_t)p.hdr[tile_idx] << 2;
            const uint64_t e = (uint64_t)p.hdr[tile_idx + 1] << 2;
            if (e > a) {
                const uint8_t* seg = p.blob + a;
                const uint32_t* mask = reinterpret_cast<const uint32_t*>(seg);
                const uint32_t mw = mask[b >> 5];
                if ((mw >> (b & 31)) & 1u) {
                    int rank = __popc(mw & ((1u << (b & 31)) - 1u));
                    int m = 0;
                    for (int j = 0; j < words; ++j) {
                        const int c = __popc(mask[j]);
                        m += c;
                        if (j < (b >> 5)) rank += c;
                    }
                    const uint8_t* codes = seg + 4 * words;
                    const int code = (int)codes[rank];
                    int32_t c2[8];
                    if (code < 240) {
                        mcw1_root(code, c2);
                    } else {
                        int esc = 0;
                        for (int j = 0; j < rank; ++j) esc += (codes[j] == 255);
                        const int8_t* rec = reinterpret_cast<const int8_t*>(codes + m + 8 * esc);
#pragma unroll
                        for (int i = 0; i < 8; ++i) c2[i] = (int32_t)rec[i];
                    }
                    mcw1_add_carry(n, c2, k);
                }
            }
        }

        const float scale = mcw1_bits_to_f32(mcw1_half_bits(p.scales[row]));
        uint16_t bf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float f = (scale * (float)n[i]) * 0.5f;
            bf[i] = mcw1_bf16_bits(mcw1_f32_to_bits(f));
        }
        uint4 pack;
        pack.x = (uint32_t)bf[0] | ((uint32_t)bf[1] << 16);
        pack.y = (uint32_t)bf[2] | ((uint32_t)bf[3] << 16);
        pack.z = (uint32_t)bf[4] | ((uint32_t)bf[5] << 16);
        pack.w = (uint32_t)bf[6] | ((uint32_t)bf[7] << 16);
        *reinterpret_cast<uint4*>(o) = pack;
    }
}

__global__ __launch_bounds__(256) void mcw1_decode_labels_kernel(
    const int64_t* __restrict__ labels,
    int64_t count,
    int32_t k,
    bool normative,
    int32_t* __restrict__ out) {
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < count;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const uint32_t L = (uint32_t)labels[idx];
        int32_t n[8];
        if (normative) {
            mcw1_decode_ref(L, k, n);
        } else {
            mcw1_decode(L, k, n);
        }
        int32_t* dst = out + idx * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = n[i];
    }
}

__global__ __launch_bounds__(256) void mcw1_root_table_kernel(int32_t* __restrict__ out) {
    const int code = (int)threadIdx.x;
    if (code >= 240) return;
    int32_t c2[8];
    mcw1_root(code, c2);
    int32_t* dst = out + code * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = c2[i];
}

static inline int64_t mcw1_row_stride_bytes(int64_t cols, int64_t k) {
    return 4 * ((cols * k + 63) / 64);
}

static inline int max_grid_x_for(const at::Tensor& t) {
    int lim = 65535;
#if defined(__HIP_PLATFORM_AMD__)
    C10_HIP_CHECK(hipDeviceGetAttribute(&lim, hipDeviceAttributeMaxGridDimX, t.device().index()));
#else
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&lim, cudaDevAttrMaxGridDimX, t.device().index()));
#endif
    return lim > 0 ? lim : 65535;
}

void gather_bf16(
    const at::Tensor& ids,
    const at::Tensor& scales,
    const at::Tensor& labels,
    const at::Tensor& hdr,
    const at::Tensor& blob,
    int64_t rows,
    int64_t cols,
    int64_t k_hot,
    int64_t k_cold,
    int64_t split_row,
    int64_t cold_label_offset,
    int64_t kind,
    at::Tensor out) {
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && !ids.is_neg(),
                "mcw1_gather: ids must be contiguous non-neg CUDA/HIP tensor");
    TORCH_CHECK(ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong,
                "mcw1_gather: ids must be int32 or int64");
    TORCH_CHECK(cols > 0 && (cols % 8) == 0, "mcw1_gather: cols must be positive multiple of 8");
    TORCH_CHECK(rows >= 0, "mcw1_gather: rows must be non-negative");
    TORCH_CHECK(k_hot >= MCW1_K_MIN && k_hot <= MCW1_K_MAX, "mcw1_gather: k_hot must be in [1, 8]");
    TORCH_CHECK(k_cold >= MCW1_K_MIN && k_cold <= MCW1_K_MAX, "mcw1_gather: k_cold must be in [1, 8]");
    TORCH_CHECK(kind == 0 || kind == 1, "mcw1_gather: kind must be 0 or 1");
    TORCH_CHECK(split_row >= 0 && split_row <= rows, "mcw1_gather: split_row must be in [0, rows]");
    TORCH_CHECK(cold_label_offset >= 0 && (cold_label_offset % 4) == 0,
                "mcw1_gather: cold_label_offset must be non-negative multiple of 4");

    const int64_t nb = cols / 8;
    const int64_t ntile = (nb + MCW1_TILE_BLOCKS - 1) / MCW1_TILE_BLOCKS;
    TORCH_CHECK(ntile <= 65535, "mcw1_gather: ntile exceeds gridDim.y limit 65535");

    const int64_t stride_hot = mcw1_row_stride_bytes(cols, k_hot);
    const int64_t stride_cold = mcw1_row_stride_bytes(cols, k_cold);
    const int64_t hot_end = split_row * stride_hot;
    const int64_t cold_rows = rows - split_row;
    TORCH_CHECK(cold_label_offset >= hot_end,
                "mcw1_gather: cold_label_offset overlaps hot label band");
    const int64_t min_labels = (cold_rows > 0 ? (cold_label_offset + cold_rows * stride_cold) : hot_end)
        + MCW1_GUARD_BYTES;

    const auto dev = ids.device();
    TORCH_CHECK(scales.is_cuda() && scales.device() == dev && scales.is_contiguous()
                && scales.dim() == 1 && scales.scalar_type() == at::kHalf && scales.size(0) == rows,
                "mcw1_gather: scales must be contiguous float16 [rows] on ids.device");
    TORCH_CHECK(labels.is_cuda() && labels.device() == dev && labels.is_contiguous()
                && labels.dim() == 1 && labels.scalar_type() == at::kByte && labels.numel() >= min_labels,
                "mcw1_gather: labels must be contiguous uint8 with 16-byte guard on ids.device");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(labels.data_ptr()) % 4u) == 0u,
                "mcw1_gather: labels data_ptr must be 4-byte aligned");

    const uint32_t* hdr_ptr = nullptr;
    const uint8_t* blob_ptr = nullptr;
    if (kind == 1) {
        TORCH_CHECK(hdr.is_cuda() && hdr.device() == dev && hdr.is_contiguous() && hdr.dim() == 1
                    && (hdr.scalar_type() == at::kInt || hdr.scalar_type() == at::kUInt32)
                    && hdr.numel() == rows * ntile + 1,
                    "mcw1_gather: hdr must be contiguous int32/uint32 [rows*ntile + 1] on ids.device");
        TORCH_CHECK((reinterpret_cast<uintptr_t>(hdr.data_ptr()) % 4u) == 0u,
                    "mcw1_gather: hdr data_ptr must be 4-byte aligned");
        TORCH_CHECK(blob.is_cuda() && blob.device() == dev && blob.is_contiguous() && blob.dim() == 1
                    && blob.scalar_type() == at::kByte && blob.numel() >= MCW1_GUARD_BYTES,
                    "mcw1_gather: blob must be contiguous uint8 with 16-byte guard on ids.device");
        TORCH_CHECK((reinterpret_cast<uintptr_t>(blob.data_ptr()) % 4u) == 0u,
                    "mcw1_gather: blob data_ptr must be 4-byte aligned");
        hdr_ptr = reinterpret_cast<const uint32_t*>(hdr.data_ptr());
        blob_ptr = blob.data_ptr<uint8_t>();
    }

    const int64_t tokens = ids.numel();
    TORCH_CHECK(out.is_cuda() && out.device() == dev && out.is_contiguous()
                && out.scalar_type() == at::kBFloat16 && out.numel() == tokens * cols,
                "mcw1_gather: out must be contiguous bfloat16 [tokens, cols] on ids.device");
    TORCH_CHECK(tokens == 0 || (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16u) == 0u,
                "mcw1_gather: out data_ptr must be 16-byte aligned");
    if (tokens == 0) return;

#if defined(__HIP_PLATFORM_AMD__)
    const c10::DeviceGuard guard(dev);
    auto stream = c10::hip::getCurrentHIPStream(dev.index()).stream();
#else
    const c10::cuda::CUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
#endif

    Mcw1Params p{};
    p.labels = labels.data_ptr<uint8_t>();
    p.scales = reinterpret_cast<const uint16_t*>(scales.data_ptr());
    p.hdr = hdr_ptr;
    p.blob = blob_ptr;
    p.ids = ids.data_ptr();
    p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
    p.rows = rows;
    p.split_row = split_row;
    p.stride_hot = stride_hot;
    p.stride_cold = stride_cold;
    p.cold_label_offset = cold_label_offset;
    p.tokens = tokens;
    p.cols = (int32_t)cols;
    p.nb = (int32_t)nb;
    p.ntile = (int32_t)ntile;
    p.k_hot = (int32_t)k_hot;
    p.k_cold = (int32_t)k_cold;

    const unsigned threads = (unsigned)(nb >= MCW1_TILE_BLOCKS ? MCW1_TILE_BLOCKS : ((nb + 31) & ~31));
    const int64_t gx_cap = (int64_t)max_grid_x_for(ids);
    const dim3 grid((unsigned)(tokens < gx_cap ? tokens : gx_cap), (unsigned)ntile);
    const bool id64 = ids.scalar_type() == at::kLong;

    if (kind == 1) {
        if (id64) mcw1_gather_kernel<true, true><<<grid, threads, 0, stream>>>(p);
        else      mcw1_gather_kernel<true, false><<<grid, threads, 0, stream>>>(p);
    } else {
        if (id64) mcw1_gather_kernel<false, true><<<grid, threads, 0, stream>>>(p);
        else      mcw1_gather_kernel<false, false><<<grid, threads, 0, stream>>>(p);
    }
#if defined(__HIP_PLATFORM_AMD__)
    C10_HIP_CHECK(hipGetLastError());
#else
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}

at::Tensor decode_labels_i32(const at::Tensor& labels, int64_t k, bool normative) {
    TORCH_CHECK(labels.is_cuda() && labels.is_contiguous() && labels.dim() == 1
                && labels.scalar_type() == at::kLong,
                "decode_labels_i32: labels must be contiguous 1-D int64 CUDA/HIP tensor");
    TORCH_CHECK(k >= MCW1_K_MIN && k <= MCW1_K_MAX, "decode_labels_i32: k must be in [1, 8]");
    const int64_t count = labels.numel();
    auto out = at::empty({count, 8}, labels.options().dtype(at::kInt));
    if (count == 0) return out;
#if defined(__HIP_PLATFORM_AMD__)
    const c10::DeviceGuard guard(labels.device());
    auto stream = c10::hip::getCurrentHIPStream(labels.device().index()).stream();
#else
    const c10::cuda::CUDAGuard guard(labels.device());
    auto stream = at::cuda::getCurrentCUDAStream(labels.device().index()).stream();
#endif
    const int64_t blocks = (count + 255) / 256;
    const int64_t gx_cap = (int64_t)max_grid_x_for(labels);
    const unsigned gx = (unsigned)(blocks < gx_cap ? blocks : gx_cap);
    mcw1_decode_labels_kernel<<<gx, 256, 0, stream>>>(
        labels.data_ptr<int64_t>(), count, (int32_t)k, normative, out.data_ptr<int32_t>());
#if defined(__HIP_PLATFORM_AMD__)
    C10_HIP_CHECK(hipGetLastError());
#else
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
    return out;
}

at::Tensor root_table_i32() {
    auto out = at::empty({240, 8}, at::TensorOptions().device(at::kCUDA).dtype(at::kInt));
#if defined(__HIP_PLATFORM_AMD__)
    auto stream = c10::hip::getCurrentHIPStream().stream();
#else
    auto stream = at::cuda::getCurrentCUDAStream().stream();
#endif
    mcw1_root_table_kernel<<<1, 256, 0, stream>>>(out.data_ptr<int32_t>());
#if defined(__HIP_PLATFORM_AMD__)
    C10_HIP_CHECK(hipGetLastError());
#else
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("TILE_BLOCKS") = MCW1_TILE_BLOCKS;
    m.attr("K_MIN") = MCW1_K_MIN;
    m.attr("K_MAX") = MCW1_K_MAX;
    m.attr("GUARD_BYTES") = MCW1_GUARD_BYTES;
    m.def("gather_bf16", &gather_bf16);
    m.def("decode_labels_i32", &decode_labels_i32);
    m.def("root_table_i32", &root_table_i32);
}
