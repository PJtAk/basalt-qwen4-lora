// CPU-only PEFT import checks. A directory argument validates an external adapter instead of building fixtures.
#include "basalt/models/qwen4exp/lora/peft.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

using namespace basalt::models::qwen4exp::lora;
namespace fs = std::filesystem;

namespace {

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempDir {
    fs::path path = fs::temp_directory_path() / ("basalt peft " +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDir() { check(fs::create_directory(path), "cannot create fixture directory"); }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string name() const {
        const auto text = path.u8string();
        return std::string(reinterpret_cast<const char*>(text.data()), text.size());
    }
};

std::string change(std::string s, const std::string& from, const std::string& to) {
    const auto at = s.find(from);
    check(at != std::string::npos, "bad fixture substitution: " + from);
    s.replace(at, from.size(), to);
    return s;
}

const std::string config = R"({"peft_type":"LORA","r":2,"lora_alpha":5,"bias":"none","rank_pattern":{},)"
                           R"("base_model_name_or_path":"Qwen/Qwen4-35B-A3B","target_modules":["k_proj"]})";
const std::string prefix = "base_model.model.model.language_model.layers.3.self_attn.k_proj.";
const std::string a_desc = R"({"dtype":"F16","shape":[2,2048],"data_offsets":[0,8192]})";
const std::string b_desc = R"({"dtype":"BF16","shape":[512,2],"data_offsets":[8192,10240]})";
const std::string a_entry = "\"" + prefix + "lora_A.weight\":" + a_desc;
const std::string b_entry = "\"" + prefix + "lora_B.weight\":" + b_desc;
const std::string header = R"({"__metadata__":{"format":"pt"},)" + b_entry + "," + a_entry + "}";

struct Fixture {
    std::string json = config;
    std::string manifest = header;
    std::string data = std::string(10240, '\0');

    Fixture() {
        put(0, 0x3800);        // FP16 0.5
        put(4096, 0xbc00);     // FP16 -1, first element of A row 1
        put(8190, 1);          // FP16 subnormal
        put(8192, 0x4040);     // BF16 3
        put(8194, 0xc000);     // BF16 -2
        put(10238, 0x3f00);    // BF16 0.5
    }
    explicit Fixture(std::string cfg) : json(std::move(cfg)), manifest("{}"), data() {}
    size_t tensor(const std::string& path, char side, int rows, int cols, float first) {
        const auto begin = data.size();
        data.resize(begin + (size_t) rows * cols * sizeof(float));
        put_float(begin, first);
        manifest.pop_back();
        if (begin) manifest += ',';
        manifest += "\"" + path + ".lora_" + side + ".weight\":{\"dtype\":\"F32\",\"shape\":[" +
                    std::to_string(rows) + "," + std::to_string(cols) + "],\"data_offsets\":[" +
                    std::to_string(begin) + "," + std::to_string(data.size()) + "]}}";
        return begin;
    }
    void put_float(size_t offset, float value) {
        data.replace(offset, sizeof(float), reinterpret_cast<const char*>(&value), sizeof(float));
    }
    void put(size_t offset, uint16_t value) {
        data.replace(offset, 2, reinterpret_cast<const char*>(&value), 2);
    }
    void save(const TempDir& dir, uint64_t n = 0) const {
        std::ofstream cfg(dir.path / "adapter_config.json", std::ios::binary);
        check(bool(cfg << json), "cannot write fixture config");
        auto text = manifest;
        while (text.size() % 8) text += ' ';
        if (!n) n = text.size();
        std::ofstream dst(dir.path / "adapter_model.safetensors", std::ios::binary);
        dst.write(reinterpret_cast<const char*>(&n), sizeof n);
        check(bool(dst << text << data), "cannot write fixture weights");
    }
};

void test() {
    TempDir dir;
    Adapter out;
    std::string err;
    check(!load_peft(dir.name(), out, err) && !err.empty(), "missing files accepted");
    Fixture().save(dir);
    if (!load_peft(dir.name(), out, err)) throw std::runtime_error(err);
    check(err.empty() && out.projections.size() == 1, "failed to clear error or collect pair");
    const auto& p = out.projections.front();
    check(p.layer == 3 && p.target == Target::K && p.rank == 2 && p.scale == 2.5f && p.in == 2048 &&
          p.out == 512 && p.a.size() == 4096 && p.b.size() == 1024, "projection metadata");
    check(p.a.front() == 0.5f && p.a[2048] == -1 && p.a.back() == 0x1p-24f, "FP16 row order");
    check(p.b.front() == 3 && p.b[1] == -2 && p.b.back() == 0.5f, "BF16 row order");

    int rejected = 0;
    const auto* original = p.a.data();
    auto reject = [&](const Fixture& f, const std::string& reason, uint64_t n = 0) {
        f.save(dir, n);
        check(!load_peft(dir.name(), out, err) && !err.empty(), "accepted invalid adapter: " + reason);
        check(out.projections.size() == 1 && out.projections.front().a.data() == original &&
              out.projections.front().a.front() == 0.5f, "failed load replaced active adapter");
        ++rejected;
    };
    auto bad_config = [&](const std::string& from, const std::string& to) {
        Fixture f;
        f.json = change(config, from, to);
        reject(f, to);
    };
    bad_config("LORA", "ADALORA");
    bad_config("Qwen4-35B-A3B", "Qwen3.5-35B-A3B");
    bad_config("base_model_name_or_path", "absent_base");
    bad_config("Qwen/Qwen4-35B-A3B", "notmodels--qwen--qwen4-35b-a3b/snapshots/not-the-base");
    bad_config("none", "all");
    bad_config("k_proj", "v_proj");
    bad_config("k_proj", "down_proj");
    bad_config(R"("r":2)", R"("r":2,"\u0072":2)");
    bad_config("{}", R"({"k_proj":3})");
    bad_config("{}", R"({"k_proj":0})");
    bad_config("{}", R"({"k_proj":129})");
    bad_config("{}", R"({"k_proj":2.5})");
    bad_config("{}", R"({"v_proj":2})");
    bad_config("{}", R"({"k_.*":2})");
    for (const char* r : {"0", "-1", "129", "1.5", "2e0", "9999999999999999999999999"})
        bad_config(R"("r":2)", std::string("\"r\":") + r);
    for (const char* alpha : {"-1", "0", "1e90", "1e-500", "NaN", "\"4\""})
        bad_config(R"("lora_alpha":5)", std::string("\"lora_alpha\":") + alpha);
    for (const char* bad : {R"("use_dora":true)", R"("use_rslora":true)", R"("use_mora":true)", R"("lora_bias":true)",
                            R"("modules_to_save":["lm_head"])", R"("alpha_pattern":{"k_proj":0})",
                            R"("fan_in_fan_out":true)", R"("init_lora_weights":"pissa")",
                            R"("layers_to_transform":[3,7])", R"("alora_invocation_tokens":[1])"})
        bad_config("{", std::string("{") + bad + ",");

    auto bad_header = [&](const std::string& from, const std::string& to) {
        Fixture f;
        f.manifest = change(header, from, to);
        reject(f, to);
    };
    bad_header("layers.3.", "layers.39.");
    bad_header("layers.3.", "layers.2.");
    bad_header("layers.3.", "layers.43.");
    bad_header("layers.3.", "layers.03.");
    bad_header("self_attn.", "linear_attn.");
    bad_header("self_attn.", "self_attn.indexer.");
    bad_header("lora_B.weight", "lora_A.weight");
    bad_header("lora_B.weight", "lora_B.bias");
    bad_header("BF16", "I16");
    bad_header("512,2", "2,512");
    bad_header("512,2", "512,2,1");
    bad_header("8192,10240", "8190,10238");
    bad_header("8192,10240", "8194,10242");
    bad_header("8192,10240", "-1,2047");
    bad_header("8192,10240", "8192,18446744073709551615");
    bad_header("8192,10240", "8192,10239");
    bad_header(R"("pt")", "42");
    bad_header("pt", "p\nt");
    bad_header("pt", "\xed\xa0\x80");
    bad_header("pt", R"(\ud800)");
    bad_header("pt", R"(\x00)");
    bad_header(",", ",,");
    bad_header("}", "}junk");
    bad_header("," + a_entry, "");
    bad_header(a_entry, a_entry + "," + a_entry);
    reject(Fixture(), "overflow header", UINT64_MAX);
    Fixture bad;
    bad.put(0, 0xfc00);
    reject(bad, "FP16 negative infinity");
    bad = Fixture();
    bad.put(10238, 0x7fc0);
    reject(bad, "BF16 NaN");
    bad = Fixture();
    bad.data += 'x';
    reject(bad, "trailing byte");
    bad.data.resize(10239);
    reject(bad, "truncated data");
    bad.manifest = std::string(256 * 1024 + 1, ' ');
    reject(bad, "oversize header");

    Fixture full(change(config, R"(["k_proj"])", R"(["o_proj","v_proj","k_proj","q_proj"],"layers_to_transform":[3,39])"));
    for (int layer : {39, 3}) {
        for (char t : {'o', 'v', 'k', 'q'}) {
            const int in = t == 'o' ? 4096 : 2048, width = t == 'q' ? 8192 : t == 'o' ? 2048 : 512;
            const auto path = "model.layers." + std::to_string(layer) + ".self_attn." + t + "_proj";
            full.tensor(path, 'B', width, 2, (float) layer);
            full.tensor(path, 'A', 2, in, (float) layer);
        }
    }
    full.save(dir);
    if (!load_peft(dir.name(), out, err)) throw std::runtime_error(err);
    check(out.projections.size() == 8, "missing projection");
    for (int i = 0; i < 8; ++i) {
        const auto& z = out.projections[i];
        check(z.layer == (i < 4 ? 3 : 39) && z.target == Target(i % 4) && z.a.front() == (float) z.layer &&
              z.b.front() == (float) z.layer, "F32 order/content mismatch");
    }
    // ARA-style short names. The same hidden width is produced by different projections.
    Fixture residual(change(config, R"(["k_proj"])",
                            R"(["out_proj","down_proj","o_proj"],"layers_to_transform":[0,3])"));
    auto pair = [&](const std::string& path, int width) {
        const std::string stem = "base_model.model.model.language_model.layers." + path;
        residual.tensor(stem, 'A', 2, width, 1.25f);
        residual.tensor(stem, 'B', 2048, 2, -3.0f);
    };
    pair("0.linear_attn.out_proj", 4096);
    pair("0.mlp.shared_expert.down_proj", 512);
    pair("3.self_attn.o_proj", 4096);
    pair("3.mlp.shared_expert.down_proj", 512);
    residual.save(dir);
    if (!load_peft(dir.name(), out, err, residual.data.size())) throw std::runtime_error(err);
    check(out.projections.size() == 4 && out.projections[0].target == Target::GdnOut &&
          out.projections[0].layer == 0 && out.projections[0].in == 4096 &&
          out.projections[1].target == Target::SharedDown && out.projections[1].in == 512 &&
          out.projections[2].target == Target::O && out.projections[3].target == Target::SharedDown,
          "QSA, GDN and shared targets on mixed layer types");
    for (const auto& z : out.projections)
        check(z.out == 2048 && z.scale == 2.5f && z.a[0] == 1.25f && z.b[0] == -3.0f, "residual factor values");
    const auto* active = out.projections.front().a.data();
    check(!load_peft(dir.name(), out, err, residual.data.size() - 1) &&
          err.find("budget") != std::string::npos && out.projections.front().a.data() == active,
          "FP32 host limit or failed load not atomic");

    residual.json = change(config, R"(["k_proj"])",
        R"(["model.language_model.layers.0.linear_attn.out_proj","model.language_model.layers.3.self_attn.o_proj",)"
        R"("model.language_model.layers.0.mlp.shared_expert.down_proj","model.language_model.layers.3.mlp.shared_expert.down_proj"])");
    residual.save(dir);
    if (!load_peft(dir.name(), out, err)) throw std::runtime_error(err);
    auto invalid = [&](const Fixture& f, const std::string& reason) {
        const auto* before = out.projections.front().a.data();
        f.save(dir);
        check(!load_peft(dir.name(), out, err) && !err.empty(), "accepted invalid adapter: " + reason);
        check(out.projections.front().a.data() == before, "failed residual load replaced previous factors");
        ++rejected;
    };
    for (const char* path : {"0.mlp.experts.down_proj", "0.mlp.shared_expert.gate_proj", "00.mlp.shared_expert.down_proj",
                             "40.mlp.shared_expert.down_proj", "1.mlp.shared_expert.down_proj"}) {
        Fixture f = residual;
        f.json = change(f.json, "0.mlp.shared_expert.down_proj", path);
        invalid(f, path);
    }
    for (const char* path : {"3.linear_attn.out_proj", "0.self_attn.o_proj", "0.linear_attn.o_proj",
                             "0.mlp.experts.down_proj", "0.mlp.shared_expert.down_proj", "-0.linear_attn.out_proj"}) {
        Fixture f = residual;
        f.manifest = change(f.manifest, "0.linear_attn.out_proj", path);
        invalid(f, path);
    }
    Fixture missing = residual;
    missing.json = change(missing.json, R"(["model.)", R"(["model.language_model.layers.1.linear_attn.out_proj","model.)");
    invalid(missing, "missing layer-qualified pair");
    // PEFT ParamWrapper: the config names the parameter but tensors name its parent.
    // The rank override is per expert; the first matching alpha rule wins.
    Fixture experts(R"({"peft_type":"LORA","r":1,"lora_alpha":5,"base_model_name_or_path":"Qwen/Qwen4-35B-A3B",)"
                    R"("rank_pattern":{"mlp\\.experts\\.down_proj":2},)"
                    R"("alpha_pattern":{"^model.language_model.layers.0.mlp.experts.down_proj$":6,"down_proj":8},)"
                    R"("target_modules":[],"target_parameters":["model.language_model.layers.0.mlp.experts.down_proj"]})");
    const std::string stem = "base_model.model.model.language_model.layers.0.mlp.";
    const size_t b = experts.tensor(stem + "experts", 'B', 2048, 512, 0);
    const size_t a = experts.tensor(stem + "experts", 'A', 512, 512, 0);
    for (int e = 0; e < 256; ++e) {
        for (int r = 0; r < 2; ++r) {
            const float value = (float) (e * 2 + r + 1);
            experts.put_float(a + ((e * 2 + r) * 512 + 511) * 4, value);
            for (int row : {0, 63, 64, 2047})
                experts.put_float(b + ((row * 2 + r) * 256 + e) * 4, value + (float) row);
        }
    }
    experts.save(dir);
    if (!load_peft(dir.name(), out, err, experts.data.size())) throw std::runtime_error(err);
    check(out.projections.size() == 1, "expected one fused expert parameter");
    const auto& ep = out.projections.front();
    check(ep.target == Target::ExpertDown && ep.layer == 0 && ep.rank == 2 && ep.scale == 3 &&
          ep.in == 512 && ep.out == 2048 && ep.a.size() == 512 * 512 && ep.b.size() == 512 * 2048,
          "routed dimensions, rank override or PEFT scale");
    for (int e = 0; e < 256; ++e) {
        for (int r = 0; r < 2; ++r) {
            const float value = (float) (e * 2 + r + 1);
            check(ep.a[(e * 2 + r) * 512 + 511] == value, "wrong expert/rank in A");
            for (int row : {0, 63, 64, 2047})
                check(ep.b[(e * 2048 + row) * 2 + r] == value + (float) row, "interleaved expert/rank in B");
        }
    }
    for (const char* path : {"mlp.shared_expert.down_proj", "mlp.experts.gate_up_proj", "mlp.experts",
                             "mlp.experts.down_proj.weight"}) {
        Fixture f = experts;
        f.json = change(f.json, ".mlp.experts.down_proj\"]", "." + std::string(path) + "\"]");
        invalid(f, path);
    }
    for (const char* path : {"experts.down_proj", "experts.0.down_proj", "experts.base_layer", "shared_expert.down_proj"}) {
        Fixture f = experts;
        f.manifest = change(f.manifest, ".experts.lora_", "." + std::string(path) + ".lora_");
        invalid(f, path);
    }
    Fixture wrong = experts;
    wrong.json = change(wrong.json, "target_parameters", "other_parameters");
    invalid(wrong, "undeclared wrapped parameter");
    wrong = experts;
    wrong.json = change(wrong.json, "{", R"({"lora_dropout":0.1,)");
    invalid(wrong, "nonzero parameter dropout");
    wrong = experts;
    wrong.manifest = change(wrong.manifest, "2048,512", "2048,2,256");
    invalid(wrong, "unexpected unflattened expert B");
    wrong = experts;
    wrong.manifest = change(wrong.manifest, "512,512", "256,512");
    invalid(wrong, "missing expert rank lanes");
    wrong = experts;
    wrong.put_float(b + (2048 * 512 - 1) * 4, std::numeric_limits<float>::infinity());
    invalid(wrong, "nonfinite final expert B");

    // Same suffix, distinct projections and ranks. Neither inherits the other's declaration.
    experts.json = change(experts.json, "[]", R"(["down_proj"])");
    experts.tensor(stem + "shared_expert.down_proj", 'A', 1, 512, 2);
    experts.tensor(stem + "shared_expert.down_proj", 'B', 2048, 1, 1);
    experts.save(dir);
    if (!load_peft(dir.name(), out, err)) throw std::runtime_error(err);
    check(out.projections.size() == 2 && out.projections.front().target == Target::SharedDown &&
          out.projections.front().rank == 1 && out.projections.front().scale == 8 &&
          out.projections.back().target == Target::ExpertDown && out.projections.back().rank == 2 &&
          out.projections.back().scale == 3, "shared and routed down_proj collision");
    std::printf("ok: FP16/BF16/F32, Q/K/V/O, GDN, shared, routed, %d invalid fixtures rejected atomically\n", rejected);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) test();
        for (int i = 1; i < argc; ++i) {
            Adapter adapter;
            std::string err;
            if (!load_peft(argv[i], adapter, err)) throw std::runtime_error(err);
            size_t bytes = 0, routed_bytes = 0, routed_count = 0, gdn = 0, shared = 0;
            int lo = 128, hi = 0;
            for (const auto& p : adapter.projections) {
                const auto n = sizeof(float) * (p.a.size() + p.b.size());
                bytes += n;
                if (p.target == Target::ExpertDown) {
                    routed_bytes += n;
                    ++routed_count;
                }
                gdn += p.target == Target::GdnOut;
                shared += p.target == Target::SharedDown;
                lo = std::min(lo, p.rank);
                hi = std::max(hi, p.rank);
            }
            const auto total = adapter.projections.size();
            std::printf("ok: %zu projections (QSA %zu, GDN %zu, shared %zu, routed %zu), "
                        "rank %d..%d, %zu bytes FP32 (%zu ordinary + %zu routed)\n",
                        total, total - gdn - shared - routed_count, gdn, shared, routed_count,
                        lo, hi, bytes, bytes - routed_bytes, routed_bytes);
        }
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
