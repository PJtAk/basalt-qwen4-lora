#pragma once

#include <cstddef>

namespace basalt::kernels::cpu {

/// Optional low-rank update to one job's down projection, without its route weight.
/// The caller slices A[rank,ff] and B[rank,embd] by logical expert, never by cache slot.
struct ExpertDelta {
    const float* a = nullptr;
    const float* b = nullptr;
    float scale = 0;
    int rank = 0;
    int out = 0;

    void shrink(const float* x, int width, float* z) const {
        for (int r = 0; r < rank; ++r) {
            const float* row = a + (std::size_t) r * width;
            float dot = 0;
            for (int i = 0; i < width; ++i) dot += row[i] * x[i];
            z[r] = dot;
        }
    }

    void expand(const float* z, float* y, int begin, int end) const {
        for (int r = 0; r < rank; ++r) {
            const float sr = scale * z[r];
            const float* row = b + (std::size_t) r * out;
            for (int i = begin; i < end; ++i) y[i] += sr * row[i];
        }
    }
};

}  // namespace basalt::kernels::cpu
