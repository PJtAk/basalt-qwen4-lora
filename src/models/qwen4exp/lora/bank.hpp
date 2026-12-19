#pragma once

#include "basalt/core/ram_load.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/lora/peft.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace basalt::models::qwen4exp::lora {

// Owned by one startup and called by its single-slot serving thread after the previous request has drained.
class Bank {
public:
    // The dry run and the live arena share this budget, excluding descriptor and workspace overhead.
    static std::size_t ordinary_bytes(int mib) {
        return mib ? (std::size_t) mib << 20 : Device::max_bytes();
    }
    bool init(core::ModelGeometry& g, std::string& err, bool allow_routed = true, int ordinary_mib = 0);
    bool load(std::uint64_t generation, const std::string& dir, std::string& err);
    bool unload(std::uint64_t generation, std::string& err);
    bool select(std::uint64_t generation, std::string& err);

    // Keep room for the incoming generation alongside live ones. Only the mapped window is pinned.
    static uint64_t host_headroom() {
        return kHostBytes + kImportSlack + Device::kRoutedBytes + core::pin_tracking_bytes(Device::kRoutedBytes);
    }
    // The CUDA arena is committed before the cache is sized. The later mapping may still need page tables.
    static uint64_t late_vram() {
        constexpr uint64_t page = 2ull << 20;
        return (core::pin_mapping_bytes(Device::kRoutedBytes) + page - 1) / page * page;
    }

private:
    static constexpr std::size_t kHostBytes = 512u << 20;
    static constexpr std::size_t kImportSlack = 64u << 20;   // bounded JSON trees, conversion tile and container overhead
    static constexpr std::size_t kAdapters = 8;
    Device device_;
    struct Entry {
        Adapter adapter;
        std::size_t bytes;
        bool routed;
    };
    std::map<std::uint64_t, Entry> entries_;
    std::size_t host_bytes_ = 0;
    std::size_t routed_count_ = 0;
    bool allow_routed_ = false;
    std::optional<std::uint64_t> selected_{0};
};

}  // namespace basalt::models::qwen4exp::lora
