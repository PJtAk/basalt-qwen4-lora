#pragma once

#include "basalt/models/qwen4exp/lora/routed.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::lora {

/// The GPU part of one verifier plan. The grouped H entries use xt::xh_pos, while
/// ids and the unweighted down rows are in token/pick order. start[0] may be nonzero.
struct RoutedTiles {
    const int32_t *start, *groups, *dst, *ids;
    int pairs;
    bool bf16;

#if defined(__CUDACC__)
    __host__ __device__
#endif
    bool resolve(int entry, int& row, int& expert) const {
        if (entry < 0 || entry >= pairs || *groups <= 0 || *groups > pairs ||
            entry < start[0] || entry >= start[*groups]) return false;
        row = dst[entry];
        if ((unsigned) row >= (unsigned) pairs) return false;
        expert = ids[row];
        return (unsigned) expert < RoutedTable::experts;
    }
};

bool add_routed_tiles(const RoutedSlot* slot, const RoutedTiles& plan, const uint16_t* h, float* down,
                      void* stream, std::string& err);

/// Consecutive GPU segments of a prompt in the expert walk's order. Each bounds
/// entry is an absolute row; only H may have been rebased to the first row.
/// Without bounds: a single expert with rows starting at zero.
struct RoutedPrompt {
    static constexpr int limit = 128;
    int n = 0, rows = 0, h_start = 0;
    const int32_t* bounds = nullptr;
    int32_t expert[limit]{};
    // NVFP4 folds the pack's down scale into H. The adapter does not use it.
    const float* down_scale[limit]{};
    int32_t* bad_scale = nullptr;
};

enum class PromptRows { F32, F16, BF16, BF16ToBF16 };

bool add_routed_prompt(const RoutedSlot* slot, const RoutedPrompt& plan, const void* h, void* down,
                       PromptRows kind, void* stream, std::string& err);

}  // namespace basalt::models::qwen4exp::lora
