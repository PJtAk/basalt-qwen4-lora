// src/program/serve/lora.hpp - request keys and local-only adapter control on the solo command stream.
#pragma once

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>

namespace basalt::program::serve::runtime_lora {

inline bool generation(std::string_view text, uint64_t& out) {
    if (text.empty()) return false;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
    return r.ec == std::errc{} && r.ptr == text.data() + text.size() && out != 0;
}

inline bool valid_name(std::string_view name) {
    const auto alnum = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    if (name.empty() || name.size() > 64 || !alnum(name.front()) || name.back() == '.') return false;
    for (char c : name) if (!alnum(c) && c != '-' && c != '_' && c != '.') return false;
    return true;
}

inline std::string utf8(const std::filesystem::path& path) {
    const auto bytes = path.u8string();
    return {bytes.begin(), bytes.end()};
}

/// Resolve the operator's root once at startup. The operator owns it and must keep it read-only to clients.
inline bool canonical_root(std::string& root) {
    namespace fs = std::filesystem;
    const fs::path path(std::u8string(root.begin(), root.end()));
    std::error_code ec;
    if (!path.is_absolute() || !fs::is_directory(path, ec)) return false;
    const auto dir = fs::canonical(path, ec);
    if (ec) return false;
    root = utf8(dir);
    return true;
}

/// The protocol takes a name only, never a path. Reject symlinks, junction escapes and non-regular payloads.
inline bool directory(const std::string& root, const std::string& name, std::string& out) {
    namespace fs = std::filesystem;
    if (root.empty() || !valid_name(name)) return false;
    const fs::path path = fs::path(std::u8string(root.begin(), root.end())) / name;
    std::error_code ec;
    if (!fs::is_directory(fs::symlink_status(path, ec)) || fs::canonical(path, ec) != path || ec) return false;
    for (const char* file : {"adapter_config.json", "adapter_model.safetensors"}) {
        const auto item = path / file;
        if (!fs::is_regular_file(fs::symlink_status(item, ec)) || fs::canonical(item, ec) != item || ec) return false;
    }
    out = utf8(path);
    return true;
}

/// A validation error can quote untrusted config text. Never let it write another protocol line.
inline std::string reason(std::string error) {
    if (error.empty()) return "operation refused";
    for (char& c : error) if ((unsigned char) c < 32) c = ' ';
    return error.substr(0, 512);
}

/// A request pins the same process-local generation for both the model and the cache. Zero is
/// the base model. A failed bind must not switch namespaces or relabel the previous prefix.
template<class Session, class Cache>
bool bind_request(Session& session, Cache& cache, uint64_t gen, std::string& error) {
    if (!session.set_lora(gen, error)) return false;
    cache.select_cache_generation(gen);
    return true;
}

/// Process between requests only. A retired generation is never reused, even if its name loads again.
template<class Session, class Cache>
std::string change(const std::string& line, const std::string& root, uint64_t& last, Session& session, Cache& cache) {
    if (root.empty() || !session.supports_lora()) return "LORA ERR runtime LoRA is disabled";
    std::istringstream input(line);
    std::string cmd, op, id, name, extra, path, err;
    uint64_t gen = 0;
    if (!(input >> cmd >> op >> id) || cmd != "LORA" || !generation(id, gen) ||
        (op != "LOAD" && op != "UNLOAD") || (op == "LOAD" && !(input >> name)) || (input >> extra))
        return "LORA ERR expected LOAD <generation> <name> or UNLOAD <generation>";
    if (op == "LOAD") {
        if (gen <= last) return "LORA ERR expected a new generation";
        if (!directory(root, name, path)) return "LORA ERR invalid local adapter directory";
        if (!session.load_lora(gen, path, err)) return "LORA ERR " + reason(err);
        last = gen;
    } else {
        // Detach before releasing any host weights, including after a failed bind. This isn't
        // a request for the base model: evict only the successfully retired generation.
        if (!session.set_lora(0, err) || !session.unload_lora(gen, err)) return "LORA ERR " + reason(err);
        cache.forget_cache_generation(gen);
    }
    return "LORA OK " + std::to_string(gen);
}

}  // namespace basalt::program::serve::runtime_lora
