#pragma once

#include "basalt/kernels/cpu/expert_delta.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp::lora {

/// One layer's A[expert,rank,ff], B[expert,rank,embd]. The host and the graph have
/// separate tables: a mapped allocation need not have identical host and device addresses.
struct RoutedSlot {
    const float* a;
    const float* b;
    float scale;
    int rank;
};

/// Transpose routed B from PEFT loader order [expert,embd,rank] to [expert,rank,embd]
/// so both GPU warps (over mapped host PCIe) and CPU SIMD read B contiguously.
inline void transpose_routed_b(const float* src, float* dst, int rank, int experts = 256) {
    constexpr int kOut = kA3b.embd;
    for (int e = 0; e < experts; ++e) {
        const float* se = src + (std::size_t) e * kOut * rank;
        float* de = dst + (std::size_t) e * rank * kOut;
        for (int j = 0; j < kOut; ++j)
            for (int r = 0; r < rank; ++r)
                de[(std::size_t) r * kOut + j] = se[(std::size_t) j * rank + r];
    }
}

struct RoutedTable {
    static constexpr int layers = 40, experts = 256;
    RoutedSlot slots[layers]{};

    kernels::cpu::ExpertDelta expert(int64_t layer, int64_t id) const {
        if (layer < 0 || layer >= layers || id < 0 || id >= experts) return {};
        const auto& s = slots[layer];
        if (!s.rank) return {};
        const auto offset = (std::size_t) id * s.rank;
        return {s.a + offset * kA3b.ff, s.b + offset * kA3b.embd, s.scale, s.rank, kA3b.embd};
    }
};

}  // namespace basalt::models::qwen4exp::lora
