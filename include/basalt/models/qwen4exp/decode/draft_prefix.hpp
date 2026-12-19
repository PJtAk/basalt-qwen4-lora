// The verified prefix is reusable. The drafter's KV, which may contain rejected
// tokens, unwritten cells or proposals from another generation, is not.
#pragma once

#include <cstdint>

namespace basalt::core {

/// MTP never runs the sparse indexer, so it can encode a request floor
/// in the step's unused indexer count. A normal (nonnegative) count
/// decodes to a negative bound: window_ids keeps the original window.
constexpr int32_t mtp_floor_record(int32_t floor) { return ~floor; }

/// Only one request runs in a runtime-LoRA engine. Keep a single contiguous run
/// of freshly written MTP cells in a single store. A skip (e.g. suffix lookup),
/// a rewind or switching stores starts a new run, never filling gaps by inference.
class MtpDraftRun {
public:
    void reset() { store_ = -1; }
    int64_t floor(int store, int64_t pos) const {
        return store == store_ && pos == end_ ? first_ : pos;
    }
    void wrote(int store, int64_t pos, int64_t count) {
        if (count <= 0) return;
        first_ = floor(store, pos);
        end_ = pos + count;
        store_ = store;
    }
private:
    int store_ = -1;
    int64_t first_ = 0, end_ = 0;
};

}  // namespace basalt::core
