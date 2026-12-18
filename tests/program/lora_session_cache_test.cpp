// The real solo dispatcher, parser, prefix matcher and request loop over a CPU stand-in.
// Its rolling state depends on every processed ID and the selected generation.
#include "session_runtime.hpp"

#include <cstdlib>
#include <memory>
#include <set>
#include <string>

namespace {
using namespace basalt;
using namespace basalt::model;
using namespace basalt::program::serve;

void require(bool ok, const char* text) {
    if (!ok) {
        std::printf("FAIL: %s\n", text);
        std::exit(1);
    }
}

struct TestModel final : LoadedModel {
    ModelDesc desc_;
    TestModel() { desc_.n_vocab = 32000; }
    const ModelDesc& desc() const override { return desc_; }
    Result plan(const LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<ModelSession>>&) override { return {}; }
    Result attach(const LoadRequest&, std::vector<std::unique_ptr<ModelSession>>&) override { return {}; }
};

struct TestSession final : ModelSession {
    std::set<uint64_t> registered{1, 2};
    uint64_t bound = 0, owner = 0, checksum = 0;
    int64_t first = -1, held = 0;

    int64_t draft_from = -1;
    bool draft_keep_live = false;
    void begin_lora_draft(int64_t resume, bool keep_live = false) override {
        draft_from = resume;
        draft_keep_live = keep_live;
    }
    bool supports_lora() const override { return true; }
    bool unload_lora(uint64_t generation, std::string&) override { return registered.erase(generation) != 0; }
    bool set_lora(uint64_t generation, std::string&) override {
        if (generation && !registered.count(generation)) return false;
        bound = generation;
        return true;
    }
    Result set_logit_bias(const float*) override { return {}; }
    void read(int64_t at, const int32_t* tokens, int n) {
        if (first < 0) first = at;
        if (!at) { owner = bound; held = 0; checksum = bound; }
        require(at == held, "gap in the live history");
        require(owner == bound, "another generation's state reused");
        for (int i = 0; i < n; ++i) checksum = checksum * 257 + tokens[i];
        held += n;
    }
    Result prefill_chunk(const PrefillRequest& r) override {
        read(r.pos, r.tokens, r.n_tokens);
        return {};
    }
    Result decode_window(const DecodeRequest& r) override {
        read(r.pos, r.tokens, r.n_tokens);
        require(r.n_tokens == 1 && r.next_token != nullptr, "expected direct decode");
        *r.next_token = 90 + static_cast<int32_t>(checksum % 8);
        return {};
    }
};

void run(bool lora, int cache) {
    program::CommonOptions options;
    options.batch = 1;
    options.max_context = 8192;
    options.spec = 0;
    options.prompt_cache = cache;
    options.lora_root = lora ? "synthetic" : "";
    options.conversation_cache_min_tokens = 128;   // isolate live hits from parked-image hits
    core::ModelFile file;
    Started started;
    started.model = std::make_unique<TestModel>();
    auto s = std::make_unique<TestSession>();
    auto& sess = *s;
    started.sessions.push_back(std::move(s));
    std::string err;
    SessionRuntime rt(options, file, err, started);
    rt.text_tokenizer_note = "ids only";
    require(rt.init_before_input() == 0, "initialization");
    rt.last_lora_generation = 2;
    const auto command = [&](std::string line) {
        rt.in_lines.push_back(std::move(line));
        require(rt.dispatch() == Flow::next, "command failed");
    };
    // Reported hit counts alone are insufficient: check where execution actually starts
    // and that its final state equals a full cold read of the same tokens.
    const auto gen = [&](uint64_t id, int n, int expect) {
        sess.first = sess.draft_from = -1;
        sess.draft_keep_live = false;
        std::string line = "GEN 1 ";
        if (id) line += "lora=" + std::to_string(id) + " ";
        uint64_t sum = id;
        for (int i = 1; i <= n; ++i) {
            if (i > 1) line += ',';
            line += std::to_string(i);
            sum = sum * 257 + i;
        }
        command(std::move(line));
        require(sess.first == expect && rt.pp_from == expect, "unexpected prefill position");
        require(sess.draft_from == (lora ? expect : -1), "draft reset must match the LoRA resume only");
        require(sess.draft_keep_live == (lora && expect > 0), "keep_live must hold only on same-generation live reuse");
        require(sess.checksum == sum && sess.held == n, "cold reference mismatch");
    };
    gen(0, 32, 0);
    gen(0, 34, cache ? 32 : 0);
    if (!lora) return;
    gen(1, 36, 0);
    gen(1, 38, cache ? 36 : 0);
    gen(2, 40, 0);
    gen(2, 42, cache ? 40 : 0);
    gen(0, 44, 0);
    gen(1, 46, 0);
    command("LORA UNLOAD 1");
    require(!sess.registered.count(1) && !rt.live_ok, "retired live state");
    sess.registered.insert(3);
    gen(3, 48, 0);
    sess.first = -1;
    command("GEN 1 lora=1 1,2,3");
    require(sess.first == -1, "retired generation bound");
    gen(3, 50, cache ? 48 : 0);
    command("LORA UNLOAD 2");   // detaches the device, but does not own the active history
    gen(3, 52, cache ? 50 : 0);
    command("LORA UNLOAD 3");
    gen(0, 54, 0);
}
}  // namespace

int main() {
    run(false, 6);
    run(true, 0);
    run(true, 6);
    return 0;
}
