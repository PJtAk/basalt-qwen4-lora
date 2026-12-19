// Qwen4-35B-A3B LoRA import. Validate the entire manifest before allocating or decoding the first matrix.
#include "basalt/models/qwen4exp/lora/peft.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "../../../program/grammar/json_value.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace basalt::models::qwen4exp::lora {
namespace {

using Json = program::grammar::JsonValue;
using Type = Json::Type;
using View = std::string_view;
using Path = std::filesystem::path;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

// The grammar reader preserves every key. Reject duplicates after unescaping (including in metadata),
// invalid Unicode and unescaped controls, which are not errors for the grammar reader.
bool utf8(View text) {
    for (size_t i = 0; i < text.size();) {
        const auto first = (uint8_t) text[i++];
        if (first < 128) continue;
        if (first < 0xc2 || first > 0xf4) return false;
        const int n = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        uint32_t cp = first & (0x3fU >> n);
        for (int j = 0; j < n; ++j) {
            if (i == text.size() || (text[i] & 0xc0) != 0x80) return false;
            cp = (cp << 6) | (text[i++] & 0x3f);
        }
        if ((n == 2 && cp < 0x800) || (n == 3 && cp < 0x10000) || (cp >= 0xd800 && cp <= 0xdfff) ||
            cp > 0x10ffff) return false;
    }
    return true;
}

void check_json(const Json& value) {
    if (value.is(Type::String)) require(utf8(value.s), "invalid UTF-8 in JSON");
    std::set<View> seen;
    for (const auto& [key, child] : value.members) {
        require(utf8(key) && seen.insert(key).second, "invalid or duplicate JSON key");
        check_json(child);
    }
    for (const auto& child : value.items) check_json(child);
}

Json read_json(std::ifstream& file, uint64_t bytes, bool header) {
    require(bytes > 0 && bytes <= 256 * 1024, "invalid JSON size (limit 256 KiB)");
    std::string text((size_t) bytes, '\0');
    require(bool(file.read(text.data(), (std::streamsize) bytes)), "truncated JSON");
    if (header) require(text.front() == '{', "invalid safetensors header");
    bool quoted = false;
    for (size_t i = 0; i < text.size(); ++i) {
        if (quoted && text[i] == '\\') ++i;
        else if (text[i] == '"') quoted = !quoted;
        else if (quoted && (uint8_t) text[i] < 32) throw std::runtime_error("unescaped control in JSON");
    }
    Json obj;
    std::string err;
    if (!program::grammar::JsonReader::parse(text, obj, err)) throw std::runtime_error(err);
    require(obj.is(Type::Object), "expected a JSON object");
    check_json(obj);
    return obj;
}

std::ifstream open_file(const Path& dir, const char* name, uint64_t& size) {
    const auto path = dir / name;
    std::error_code ec;
    require(std::filesystem::is_regular_file(path, ec), std::string("missing file: ") + name);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff end = file.tellg();
    require(end >= 0 && bool(file.seekg(0)), std::string("cannot read ") + name);
    size = (uint64_t) end;
    return file;
}

const Json& field(const Json& obj, const char* name, Type t) {
    const auto* v = obj.get(name);
    require(v && v->is(t), std::string("missing or invalid ") + name);
    return *v;
}

int64_t number(const Json& j) {
    int64_t n = 0;
    require(j.parse_int64(n) && j.s.front() != '-', "expected a nonnegative integer");
    return n;
}

using Key = std::pair<int, Target>;

struct Module {
    Target target;
    View name;
    int in, out;
};

constexpr int kExperts = 256;
constexpr Module routed{Target::ExpertDown, "mlp.experts.down_proj", kA3b.ff, kA3b.embd};
constexpr Module modules[] = {
    {Target::Q, "self_attn.q_proj", kA3b.embd, 2 * kA3b.value()},
    {Target::K, "self_attn.k_proj", kA3b.embd, 2 * 256},
    {Target::V, "self_attn.v_proj", kA3b.embd, 2 * 256},
    {Target::O, "self_attn.o_proj", kA3b.value(), kA3b.embd},
    {Target::GdnOut, "linear_attn.out_proj", kA3b.value(), kA3b.embd},
    {Target::SharedDown, "mlp.shared_expert.down_proj", kA3b.ff, kA3b.embd},
};

bool strip(View& s, View token) {
    if (!s.starts_with(token)) return false;
    s.remove_prefix(token.size());
    return true;
}

bool text_layers(View& s) {
    auto part = s;
    strip(part, "base_model.model.");
    strip(part, "model.");
    strip(part, "language_model.");
    if (!strip(part, "layers.")) return false;
    s = part;
    return true;
}

int layer_index(int64_t n) {
    require(n >= 0 && n < 40, "expected a Qwen4-35B-A3B text layer in [0,39]");
    return (int) n;
}

int take_layer(View& s) {
    int layer = 0;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), layer);
    require(result.ec == std::errc{} && s.front() != '-' &&
            (s.front() != '0' || result.ptr == s.data() + 1), "invalid layer number");
    s.remove_prefix((size_t) (result.ptr - s.data()));
    require(strip(s, "."), "missing layer module");
    return layer_index(layer);
}

bool applies(int layer, Target t) {
    if (t == Target::SharedDown || t == Target::ExpertDown) return true;
    return (layer % 4 == 3) == (t != Target::GdnOut);
}

// PEFT accepts a module name suffix in the config, but the tensor path is always fully qualified.
const Module& module(View name, bool suffix) {
    for (const auto& m : modules) {
        if (m.name == name) return m;
        if (suffix && !name.empty() && m.name.size() > name.size() &&
            m.name.ends_with(name) && m.name[m.name.size() - name.size() - 1] == '.') return m;
    }
    throw std::runtime_error("unsupported LoRA module: " + Json::quote(std::string(name.substr(0, 100))));
}

int rank_value(const Json& value) {
    const auto rank = number(value);
    require(rank > 0 && rank <= 128, "LoRA rank must be in [1,128]");
    return (int) rank;
}

float alpha_value(const Json& value) {
    const auto& text = value.s;
    float alpha = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), alpha);
    require(value.is(Type::Number) && parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
            std::isfinite(alpha) && alpha > 0, "invalid lora_alpha");
    return alpha;
}

// PEFT get_pattern_key uses the first matching module/parameter suffix in JSON order. Accept
// literal dotted paths (also escaped dots, ^ and $), not arbitrary adapter-supplied regexes.
template<class T>
struct Pattern {
    std::string key;
    T value;
    bool anchored, matched = false;
};

template<class T>
std::vector<Pattern<T>> patterns(const Json& obj, const char* field_name, T (*parse)(const Json&)) {
    const auto* entries = obj.get(field_name);
    if (!entries || entries->is(Type::Null)) return {};
    require(entries->is(Type::Object) && entries->members.size() <= 256, std::string("invalid ") + field_name);
    std::vector<Pattern<T>> rules;
    for (const auto& [raw, value] : entries->members) {
        View path = raw;
        const bool anchored = strip(path, "^");
        if (path.ends_with('$')) path.remove_suffix(1);
        std::string key;
        while (!path.empty()) {
            if (strip(path, "\\.")) {
                key += '.';
                continue;
            }
            const char ch = path.front();
            require((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '.',
                    std::string("only literal module paths supported in ") + field_name);
            key += ch;
            path.remove_prefix(1);
        }
        require(!key.empty() && key.size() <= 128 && key.front() != '.' && key.back() != '.' &&
                key.find("..") == std::string::npos, std::string("invalid path in ") + field_name);
        rules.push_back({std::move(key), parse(value), anchored});
    }
    return rules;
}

template<class T>
T resolve(std::vector<Pattern<T>>& rules, View path, T fallback) {
    bool found = false;
    for (auto& rule : rules) {
        const auto& k = rule.key;
        if (path != k && (rule.anchored || !path.ends_with(k) || path[path.size() - k.size() - 1] != '.')) continue;
        rule.matched = true;
        if (!found) fallback = rule.value;
        found = true;
    }
    return fallback;
}

struct Config {
    int rank;
    float alpha;
    std::vector<Pattern<int>> ranks;
    std::vector<Pattern<float>> alphas;
    std::set<Target> targets;     // suffixes without an explicit layer
    std::set<Key> exact;          // layer-qualified declarations
    std::set<int> layers;
};

void add_target(Config& c, const Json& entry, bool parameter) {
    require(entry.is(Type::String), "expected a string in LoRA targets");
    View name = entry.s;
    const bool qualified = text_layers(name);
    const int layer = qualified ? take_layer(name) : -1;
    Target t;
    if (parameter) {
        require(name == routed.name || (!qualified && name == "experts.down_proj"),
                "target_parameters only supports mlp.experts.down_proj");
        t = routed.target;
    } else {
        t = module(name, !qualified).target;
    }
    if (qualified) {
        require(applies(layer, t) && (parameter || c.layers.empty() || c.layers.contains(layer)),
                "module incompatible with declared layer: " + Json::quote(entry.s.substr(0, 100)));
        require(c.exact.emplace(layer, t).second, "duplicate qualified LoRA target");
    } else {
        require(c.targets.insert(t).second, "duplicate LoRA target");
    }
}

Config config(const Path& dir) {
    uint64_t bytes;
    auto file = open_file(dir, "adapter_config.json", bytes);
    const auto obj = read_json(file, bytes, false);
    require(field(obj, "peft_type", Type::String).s == "LORA", "expected peft_type=LORA");
    {
        auto id = field(obj, "base_model_name_or_path", Type::String).s;
        for (char& c : id) {
            if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
            if (c == '\\') c = '/';
        }
        while (!id.empty() && id.back() == '/') id.pop_back();
        constexpr View cache = "models--qwen--qwen4-35b-a3b/snapshots/";
        const auto pos = id.rfind(cache);
        const bool snapshot = pos != std::string::npos && (!pos || id[pos - 1] == '/') &&
                id.size() == pos + cache.size() + 40 &&
                id.find_first_not_of("0123456789abcdef", pos + cache.size()) == std::string::npos;
        require(id.find('\0') == std::string::npos &&
                (id == "qwen4-35b-a3b" || id.ends_with("/qwen4-35b-a3b") || snapshot),
                "base_model_name_or_path is not Qwen4-35B-A3B");
    }
    if (const auto* b = obj.get("bias")) require(b->s == "none", "LoRA bias is unsupported");
    if (const auto* init = obj.get("init_lora_weights"))
        require(init->is(Type::Bool) || init->s == "gaussian", "unsupported init_lora_weights (requires original base)");
    for (const auto& [key, v] : obj.members) {
        if (key.starts_with("use_") || key == "fan_in_fan_out" || key == "lora_bias" || key == "ensure_weight_tying") {
            if (!v.is(Type::Null) && !(v.is(Type::Bool) && !v.b))
                throw std::runtime_error("unsupported LoRA flag: " + Json::quote(key.substr(0, 64)));
        }
    }
    for (const char* key : {"modules_to_save", "layer_replication",
                            "alora_invocation_tokens", "trainable_token_indices", "exclude_modules", "arrow_config",
                            "kasa_config", "monteclora_config", "velora_config", "astra_config", "loftq_config",
                            "corda_config", "megatron_config"}) {
        const auto* v = obj.get(key);
        require(!v || v->is(Type::Null) || (v->is(Type::Object) && v->members.empty()) ||
                (v->is(Type::Array) && v->items.empty()), std::string("unsupported ") + key);
    }
    Config c{};
    c.rank = rank_value(field(obj, "r", Type::Number));
    c.alpha = alpha_value(field(obj, "lora_alpha", Type::Number));
    c.ranks = patterns(obj, "rank_pattern", rank_value);
    c.alphas = patterns(obj, "alpha_pattern", alpha_value);
    if (const auto* pattern = obj.get("layers_pattern"))
        require(pattern->is(Type::Null) || pattern->s == "layers", "unsupported layers_pattern");
    if (const auto* layers = obj.get("layers_to_transform"); layers && !layers->is(Type::Null)) {
        if (layers->is(Type::Number)) c.layers.insert(layer_index(number(*layers)));
        else {
            require(layers->is(Type::Array) && !layers->items.empty(), "invalid layers_to_transform");
            for (const auto& l : layers->items)
                require(c.layers.insert(layer_index(number(l))).second, "duplicate layers_to_transform entry");
        }
    }
    for (bool parameter : {false, true}) {
        const auto* entries = obj.get(parameter ? "target_parameters" : "target_modules");
        if (!entries || entries->is(Type::Null)) continue;
        require(entries->is(Type::Array), "expected an array of LoRA targets");
        if (parameter && !entries->items.empty()) {
            if (const auto* d = obj.get("lora_dropout"))
                require(d->is(Type::Number) && d->as_double() == 0, "target_parameters requires zero dropout");
        }
        for (const auto& entry : entries->items) add_target(c, entry, parameter);
    }
    require(!c.targets.empty() || !c.exact.empty(), "empty target_modules and target_parameters");
    for (const auto& key : c.exact)
        require(!c.targets.contains(key.second), "overlapping qualified and generic LoRA targets");
    // A layer list restricts generic targets to compatible layers, not a Cartesian product:
    // GDN and QSA are mutually exclusive, while every layer has a shared expert.
    for (int l : c.layers) {
        // PEFT matches target_parameters separately, without the module layer filter.
        for (auto t : c.targets) if (t != routed.target && applies(l, t)) c.exact.emplace(l, t);
    }
    return c;
}

const Module& tensor_module(View name, int& layer, bool& is_a, View& prefix) {
    auto s = name;
    require(text_layers(s), "unknown tensor prefix (expected text layers)");
    auto root = name.substr(0, name.size() - s.size());
    require(prefix.empty() || prefix == root, "mixed tensor prefixes");
    prefix = root;
    layer = take_layer(s);
    constexpr View a = ".lora_A.weight", b = ".lora_B.weight";
    is_a = s.ends_with(a);
    require(is_a || s.ends_with(b), "expected lora_A.weight or lora_B.weight");
    s.remove_suffix(a.size());
    // A single PEFT ParamWrapper occupies the parent module; only the config names down_proj.
    const auto& m = s == "mlp.experts" ? routed : module(s, false);
    require(applies(layer, m.target), "projection does not belong to this text layer");
    return m;
}

struct Matrix {
    int64_t begin, end;
    View dtype;
    std::vector<float>* dst;
    bool interleaved;
};

Matrix matrix(const Json& desc, Projection& p, bool a) {
    require(desc.is(Type::Object) && desc.members.size() == 3, "invalid safetensors descriptor");
    const View dtype = field(desc, "dtype", Type::String).s;
    require(dtype == "F16" || dtype == "BF16" || dtype == "F32", "expected F16, BF16 or F32");
    const auto& shape = field(desc, "shape", Type::Array).items;
    const bool experts = p.target == routed.target;
    const int packed_rank = p.rank * (experts ? kExperts : 1);
    const int rows = a ? packed_rank : p.out, cols = a ? p.in : packed_rank;
    require(shape.size() == 2 && number(shape[0]) == rows && number(shape[1]) == cols,
            "wrong tensor shape: expected [" + std::to_string(rows) + "," + std::to_string(cols) + "]");
    const auto& offsets = field(desc, "data_offsets", Type::Array).items;
    require(offsets.size() == 2, "invalid data_offsets");
    Matrix m{number(offsets[0]), number(offsets[1]), dtype, a ? &p.a : &p.b, experts && !a};
    require(m.end - m.begin == rows * cols * (dtype == "F32" ? 4 : 2), "tensor byte count does not match shape");
    return m;
}

// PEFT ParamWrapper.get_delta_factors stores A as [expert,rank,in] but B as [out,rank,expert].
// Convert B directly to [expert,out,rank]. No second full matrix or dense expert delta is needed.
template<class T, class Decode>
void decode_matrix(std::ifstream& f, const Matrix& m, Decode decode) {
    auto& dst = *m.dst;
    dst.resize((size_t) (m.end - m.begin) / sizeof(T));
    if constexpr (std::is_same_v<T, float>) {
        if (!m.interleaved) {
            require(bool(f.read(reinterpret_cast<char*>(dst.data()), m.end - m.begin)), "truncated F32 data");
            return;
        }
    }
    constexpr size_t block = 32768;    // at most 128 KiB, always a multiple of the expert count
    static_assert(block % kExperts == 0);
    std::vector<T> buf(std::min(block, dst.size()));
    for (size_t i = 0; i < dst.size(); i += block) {
        const size_t count = std::min(block, dst.size() - i);
        require(bool(f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) (count * sizeof(T)))),
                "truncated LoRA factor data");
        if (m.interleaved) {
            for (size_t e = 0; e < kExperts; ++e) {
                auto* out = dst.data() + e * (dst.size() / kExperts) + i / kExperts;
                for (size_t j = e; j < count; j += kExperts) *out++ = decode(buf[j]);
            }
        } else {
            std::transform(buf.begin(), buf.begin() + count, dst.begin() + i, decode);
        }
    }
}

void read_matrix(std::ifstream& f, const Matrix& m) {
    if (m.dtype == "F32") decode_matrix<float>(f, m, [](float v) { return v; });
    else decode_matrix<uint16_t>(f, m, m.dtype == "F16" ? fp16_to_fp32 : bf16_to_fp32);
    for (float x : *m.dst) if (!std::isfinite(x)) throw std::runtime_error("nonfinite LoRA weight");
}

Adapter weights(const Path& dir, Config c, size_t max_bytes) {
    uint64_t bytes, n = 0;
    auto file = open_file(dir, "adapter_model.safetensors", bytes);
    require(bytes >= sizeof n && bool(file.read(reinterpret_cast<char*>(&n), sizeof n)) && n <= bytes - sizeof n,
            "invalid header size");
    const auto header = read_json(file, n, true);
    std::map<Key, Projection> pairs;
    std::set<Target> present;
    std::vector<Matrix> matrices;
    View prefix;
    for (const auto& [name, desc] : header.members) {
        if (name == "__metadata__") {
            require(desc.is(Type::Object), "invalid safetensors metadata");
            for (const auto& kv : desc.members) require(kv.second.is(Type::String), "non-string metadata");
            continue;
        }
        try {
            int layer;
            bool a;
            const auto& mod = tensor_module(name, layer, a, prefix);
            const auto t = mod.target;
            const Key key{layer, t};
            require(c.exact.contains(key) || ((t == routed.target || c.layers.empty()) && c.targets.contains(t)),
                    "tensor not declared by config");
            auto& p = pairs[key];
            if (!p.rank) {
                View root = prefix;
                strip(root, "base_model.model.");
                const auto path = std::string(root) + std::to_string(layer) + "." + std::string(mod.name);
                p.layer = layer;
                p.target = t;
                p.rank = resolve(c.ranks, path, c.rank);
                p.scale = resolve(c.alphas, path, c.alpha) / (float) p.rank;
                require(std::isfinite(p.scale) && p.scale > 0, "invalid LoRA scale");
                p.in = mod.in;
                p.out = mod.out;
            }
            matrices.push_back(matrix(desc, p, a));
            present.insert(t);
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(Json::quote(name.substr(0, 160)) + ": " + e.what());
        }
    }
    // A single prefix, canonical decimal layer indices and unique JSON keys leave at most one A and one B per pair.
    require(matrices.size() == pairs.size() * 2, "missing LoRA factor");
    for (Target t : c.targets) require(present.contains(t), "missing declared LoRA target");
    for (const auto& key : c.exact)
        require(pairs.contains(key), "missing declared projection on layer " + std::to_string(key.first));
    for (const auto& r : c.ranks) require(r.matched, "unmatched rank_pattern: " + r.key);
    for (const auto& a : c.alphas) require(a.matched, "unmatched alpha_pattern: " + a.key);
    std::sort(matrices.begin(), matrices.end(), [](const Matrix& x, const Matrix& y) { return x.begin < y.begin; });
    int64_t end = 0;
    uint64_t fp32_bytes = 0;
    for (const auto& m : matrices) {
        require(m.begin == end, "gap or overlap in safetensors data");
        end = m.end;
        fp32_bytes += (uint64_t) (m.end - m.begin) * (m.dtype == "F32" ? 1 : 2);
    }
    require(fp32_bytes <= max_bytes, "adapter needs " + std::to_string(fp32_bytes) +
            " bytes of FP32 factors; available budget " + std::to_string(max_bytes));
    require((uint64_t) end == bytes - sizeof n - n, "truncated or trailing safetensors data");
    for (const auto& m : matrices) read_matrix(file, m);
    Adapter adapter;
    for (auto& pair : pairs) adapter.projections.push_back(std::move(pair.second));
    return adapter;
}

}  // namespace

bool load_peft(const std::string& directory, Adapter& out, std::string& err) {
    return load_peft(directory, out, err, 512u << 20);
}

bool load_peft(const std::string& directory, Adapter& out, std::string& err, std::size_t max_bytes) {
    try {
        require(!directory.empty() && directory.find('\0') == std::string::npos, "invalid adapter directory");
        const Path dir(std::u8string(directory.begin(), directory.end()));
        out = weights(dir, config(dir), max_bytes);
        err.clear();
        return true;
    } catch (const std::exception& e) {
        err = std::string("LoRA: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::qwen4exp::lora
