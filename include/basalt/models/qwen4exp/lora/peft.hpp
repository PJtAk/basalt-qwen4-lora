// Qwen4-35B-A3B: a validated PEFT adapter, separate from the model's weights.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora {

enum class Target { Q, K, V, O, GdnOut, SharedDown, ExpertDown };

struct Projection {
    int layer = 0;      ///< zero-based model layer, not the QSA ordinal
    Target target = Target::Q;
    int rank = 0, in = 0, out = 0;
    float scale = 0;    ///< alpha / rank
    // Row-major [rank,in] and [out,rank]; Q includes its output gate. For ExpertDown each is
    // prefixed by a 256-entry logical expert dimension; rank and scale are per expert.
    std::vector<float> a, b;
};

struct Adapter {
    std::vector<Projection> projections;   ///< unique, sorted by (layer, target)
};

/// Reads adapter_config.json and adapter_model.safetensors only. On failure out is unchanged.
bool load_peft(const std::string& directory, Adapter& out, std::string& err);
/// The host budget counts decoded FP32 factors, checked before allocating any of them.
bool load_peft(const std::string& directory, Adapter& out, std::string& err, std::size_t max_bytes);

}  // namespace basalt::models::qwen4exp::lora
