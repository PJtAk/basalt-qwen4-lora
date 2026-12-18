// Host-only. The target can resume at any prefix regardless of what the
// previous speculative request happened to leave in the single running slot.
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/decode/draft_prefix.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "lora_draft_state_test: %s\n", message);
        std::exit(1);
    }
}

void mtp() {
    for (int32_t p : {0, 1, 8192, 131072, 256000}) {
        const int32_t record = basalt::core::mtp_floor_record(p);
        require(record < 0 && ~record == p, "floor marker is disjoint from ordinary dense steps");
    }
    basalt::core::MtpDraftRun run;
    run.wrote(0, 0, 4096);
    require(run.floor(0, 4096) == 0, "cold prefill");
    run.wrote(0, 4096, 3);  // only three verified rows of eight
    require(run.floor(0, 4099) == 0 && run.floor(0, 4104) == 4104, "rejected rows cannot fill a gap");

    run.reset();  // same adapter, live hit, no prefill before first verifier window
    require(run.floor(0, 4099) == 4099, "no stale KV on exact hit");
    run.wrote(0, 4099, 1);
    run.wrote(0, 4100, 2);
    require(run.floor(0, 4102) == 4099, "only new tail and kept rows");
    require(run.floor(0, 4101) == 4101, "rewind starts a new run");
    run.wrote(0, 4108, 2);  // suffix lookup skipped a drafter launch
    require(run.floor(0, 4110) == 4108, "skip starts a new run");
    require(run.floor(1, 4110) == 4110, "store switch");

    run.reset();  // parked adapter B returns over A, checkpoint reached via multiple chunks
    run.wrote(0, 4072, 8);
    run.wrote(0, 4080, 30);
    require(run.floor(0, 4110) == 4072, "fresh prompt chunks at absolute positions");
    run.reset();  // base or a reloaded adapter with the same name
    require(run.floor(0, 4110) == 4110, "no cross-request state");
    run.wrote(0, 0, 4110);
    require(run.floor(0, 4110) == 0, "back to a cold prompt");
}

void dflash2() {
    using Rows = basalt::core::Dflash2CtxRows;
    Rows rows;
    constexpr int32_t base[] = {1, 2};
    rows.reset(4096, base, 2);
    std::vector<int32_t> stage(Rows::kRows, -1);
    rows.note(15);
    const auto pending = rows.stage(stage.data());
    require(pending.spans == 1 && stage[0] == 15, "old generation upload staged");
    rows.note(16);   // pending but not yet staged
    rows.clear_context();
    const int32_t next[] = {2, 39};
    rows.note_prompt(next, 2);
    require(rows.scored(1) == 1 && rows.scored(2) == 1, "fixed vocabulary survives");
    require(rows.scored(15) == 0 && rows.scored(16) == 0 && rows.scored(39) == 2, "isolated dynamic vocabulary");
    require(rows.stage(stage.data()).spans == 0 && stage[0] == 15, "do not clobber in-flight staging");
    rows.sent(pending);
    rows.released();
    const auto fresh = rows.stage(stage.data());
    require(fresh.n[0] + fresh.n[1] == Rows::kRows, "clear all device rows, including after a late sent()");
    require(stage[0] == 39 && std::all_of(stage.begin() + 1, stage.end(), [](int32_t t) { return t == -1; }),
            "no ids from the previous request");
    rows.sent(fresh);
    rows.released();
    for (int32_t i = 3; i < 2048; ++i) rows.note(i);  // wrap
    rows.clear_context();
    const auto empty = rows.stage(stage.data());
    require(empty.n[0] + empty.n[1] == Rows::kRows && std::all_of(stage.begin(), stage.end(), [](int32_t t) { return t == -1; }),
            "an exact hit without new context still clears the device vocabulary");
}
}  // namespace

int main() {
    mtp();
    dflash2();
    return 0;
}
