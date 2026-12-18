#include "basalt/models/qwen4exp/kernels/routed_lora.hpp"

#include "basalt/kernels/expert_rows.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>

namespace basalt::models::qwen4exp::lora {
namespace {
constexpr int kThreads = 256, kMaxRank = 128;
constexpr int kIn = kA3b.ff, kOut = kA3b.embd;

__device__ __forceinline__ float read(float x) { return x; }
__device__ __forceinline__ float read(__half x) { return __half2float(x); }
__device__ __forceinline__ float read(__nv_bfloat16 x) { return __bfloat162float(x); }

// One CTA owns an unweighted token/expert pair. The existing combine, not this
// kernel, applies the router weight. No rank scratch can alias another stream.
template<bool Packed, class X, class Y>
__device__ __forceinline__ void add_row(const RoutedSlot& slot, int expert, const X* h, Y* y,
                                         float down_scale, int tid) {
    __shared__ float z[kMaxRank];
    const int rank = slot.rank;
    const int lane = tid & 31;
    const float* a = slot.a + (size_t) expert * rank * kIn;
    for (int r = tid / 32; r < rank; r += kThreads / 32) {
        float dot = 0;
        for (int i = lane; i < kIn; i += 32) {
            const int pos = Packed ? kernels::xt::xh_pos(i) : i;
            dot = fmaf(a[r * kIn + i], read(h[pos]), dot);
        }
        for (int j = 16; j; j >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, j);
        if (!lane) z[r] = dot / down_scale;
    }
    __syncthreads();
    const float* b = slot.b + (size_t) expert * rank * kOut;
    for (int j = tid; j < kOut; j += kThreads) {
        float sum = 0;
        for (int r = 0; r < rank; ++r) sum = fmaf(b[(size_t) r * kOut + j], z[r], sum);
        const float result = fmaf(slot.scale, sum, read(y[j]));
        if constexpr (std::is_same_v<Y, float>) y[j] = result;
        else y[j] = __float2bfloat16_rn(result);
    }
}

template<class X>
__global__ void tile_rows(const RoutedSlot* slot, RoutedTiles p, const X* h, float* down) {
    // Capture even when the layer has no adapter. Replays fetch the current slot
    // and plan, including changes to residency, dropped picks and the PCIe walk.
    const int entry = (int) blockIdx.x;
    int dst, id;
    if (!slot->rank || !p.resolve(entry, dst, id)) return;
    add_row<true>(*slot, id, h + (size_t) entry * kIn, down + (size_t) dst * kOut, 1.f, threadIdx.x);
}

template<class X, class Y>
__global__ void prompt_rows(const RoutedSlot* slot, const __grid_constant__ RoutedPrompt p, const X* h, Y* down) {
    const int q = (int) blockIdx.y;
    const int first = p.bounds ? p.bounds[q] : 0;
    const int last = p.bounds ? p.bounds[q + 1] : p.rows;
    if (!slot->rank || first + (int) blockIdx.x >= last) return;
    const float scale = p.down_scale[q] ? *p.down_scale[q] : 1.f;
    if (!isfinite(scale) || scale == 0.f) {
        if (!threadIdx.x) atomicExch(p.bad_scale, 1);
        return;
    }
    for (int row = first + (int) blockIdx.x; row < last; row += gridDim.x) {
        add_row<false>(*slot, p.expert[q], h + (size_t) (row - p.h_start) * kIn,
                       down + (size_t) row * kOut, scale, threadIdx.x);
        __syncthreads();  // every warp finished reading z before the next row
    }
}

bool launched(std::string& err) {
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    err = std::string("routed LoRA: ") + cudaGetErrorString(status);
    return false;
}

}  // namespace

bool add_routed_tiles(const RoutedSlot* slot, const RoutedTiles& p, const uint16_t* h, float* down,
                      void* stream, std::string& err) {
    if (!slot || !h || !down || !p.start || !p.groups || !p.dst || !p.ids || p.pairs < 1) {
        err = "routed LoRA: invalid verifier plan";
        return false;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    if (p.bf16) tile_rows<<<p.pairs, kThreads, 0, cs>>>(slot, p, reinterpret_cast<const __nv_bfloat16*>(h), down);
    else tile_rows<<<p.pairs, kThreads, 0, cs>>>(slot, p, reinterpret_cast<const __half*>(h), down);
    return launched(err);
}

bool add_routed_prompt(const RoutedSlot* slot, const RoutedPrompt& p, const void* h, void* down,
                       PromptRows kind, void* stream, std::string& err) {
    if (!slot || !h || !down || p.n < 1 || p.n > RoutedPrompt::limit || p.rows <= 0 ||
        p.h_start < 0 || (!p.bounds && (p.n != 1 || p.h_start != 0))) {
        err = "routed LoRA: invalid prompt plan";
        return false;
    }
    for (int i = 0; i < p.n; ++i) {
        if ((unsigned) p.expert[i] >= RoutedTable::experts || (p.down_scale[i] && !p.bad_scale)) {
            err = "routed LoRA: invalid prompt expert or missing scale check";
            return false;
        }
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid(std::min(256, (p.rows - 1) / p.n + 1), p.n);
    switch (kind) {
        case PromptRows::F32:
            prompt_rows<<<grid, kThreads, 0, cs>>>(slot, p, static_cast<const float*>(h), static_cast<float*>(down));
            break;
        case PromptRows::F16:
            prompt_rows<<<grid, kThreads, 0, cs>>>(slot, p, static_cast<const __half*>(h), static_cast<float*>(down));
            break;
        case PromptRows::BF16:
            prompt_rows<<<grid, kThreads, 0, cs>>>(slot, p, static_cast<const __nv_bfloat16*>(h), static_cast<float*>(down));
            break;
        case PromptRows::BF16ToBF16:
            prompt_rows<<<grid, kThreads, 0, cs>>>(slot, p, static_cast<const __nv_bfloat16*>(h),
                                                    static_cast<__nv_bfloat16*>(down));
            break;
        default:
            err = "routed LoRA: unknown prompt row format";
            return false;
    }
    return launched(err);
}

}  // namespace basalt::models::qwen4exp::lora
