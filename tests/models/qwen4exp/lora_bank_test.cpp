// The real importer, format admission and generation registry. Stub only the device operations to
// inject a refused mapping, a partial upload, and a failed recovery without requiring CUDA hardware.
#include "models/qwen4exp/lora/bank.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/platform/memory.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;
using namespace basalt::models::qwen4exp::lora;
namespace cpu = basalt::kernels::cpu;

bool refuse_map = false, mapped = false, pin_limit = false;
int failed_uploads = 0, binds = 0;
const Adapter* bound = nullptr;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Fixtures {
    fs::path root;
    ~Fixtures() {
        std::error_code ec;
        if (!root.empty()) fs::remove_all(root, ec);
    }
    std::string write(bool routed, int rank = 1) {
        if (root.empty()) {
            const auto temp = fs::temp_directory_path() / ("basalt-bank-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            require(fs::create_directory(temp), "cannot create fixture root");
            root = temp;
        }
        const auto dir = root / ((routed ? "routed" : "ordinary") + std::to_string(rank));
        require(fs::create_directory(dir), "cannot create fixture");
        std::ofstream cfg(dir / "adapter_config.json", std::ios::binary);
        cfg << R"({"base_model_name_or_path":"Qwen/Qwen4-35B-A3B","peft_type":"LORA","r":)" << rank
            << R"(,"lora_alpha":2,)"
            << (routed ? R"("target_modules":[],"target_parameters":["model.language_model.layers.0.mlp.experts.down_proj"]})"
                       : R"("target_modules":["down_proj"]})");
        const int n = (routed ? 256 : 1) * rank;
        const std::string path = std::string("base_model.model.model.language_model.layers.0.mlp.") +
                                 (routed ? "experts" : "shared_expert.down_proj");
        const int a = 512 * n * 2, total = a + 2048 * n * 2;
        std::string header = "{\"" + path + ".lora_A.weight\":{\"dtype\":\"F16\",\"shape\":[" +
                             std::to_string(n) + ",512],\"data_offsets\":[0," + std::to_string(a) + "]},\"" + path +
                             ".lora_B.weight\":{\"dtype\":\"F16\",\"shape\":[2048," + std::to_string(n) +
                             "],\"data_offsets\":[" + std::to_string(a) + "," + std::to_string(total) + "]}}";
        while (header.size() % 8) header.push_back(' ');
        const uint64_t len = header.size();
        std::ofstream weights(dir / "adapter_model.safetensors", std::ios::binary);
        weights.write(reinterpret_cast<const char*>(&len), sizeof len);
        weights << header << std::string(total, '\0');
        require(cfg.good() && weights.good(), "cannot write fixture");
        const auto name = dir.u8string();
        return {name.begin(), name.end()};
    }
};

void layout(ggml_type type) {
    cpu::NativeFmt f;
    std::string err;
    require(cpu::native_fmt(type, type, 2048, 512, f, err), err);
    const auto fmt = std::to_string(type) + " " + std::to_string(type);
    std::string text = "# experts v6:\n";
    for (int l = 0; l < 40; ++l)
        text += std::to_string(l) + " " + fmt + " " + std::to_string(l * 256 * f.bytes) + " " +
                std::to_string(f.bytes) + "\n";
    require(cpu::expert_layout_load_text(text, 40, 256, err, 2048, 512), err);
}

void test(const std::string& ordinary, const std::string& first, const std::string& second) {
    basalt::core::ModelGeometry g;
    Bank b;
    std::string err;
    require(b.init(g, err), err);
    require(!b.load(0, ordinary, err), "reserved generation accepted");
    require(b.load(1, ordinary, err) && !mapped, err);
    require(b.select(1, err) && bound && !Device::routed_bytes(*bound), "ordinary bind");
    const auto* stock = bound;
    require(!b.load(1, ordinary, err) && bound == stock, "duplicate replaced generation");
    require(!b.load(2, first, err) && !mapped && err.find("uniform") != std::string::npos, "unknown layout");
    layout(GGML_TYPE_NVFP4);
    bool known = false;
    (void) basalt::platform::ram_budget(&known, false);
    if (known) {
        const auto old = basalt::platform::ram_reserve();
        basalt::platform::set_ram_reserve(UINT64_MAX);
        const bool ok = b.load(2, first, err);
        basalt::platform::set_ram_reserve(old);
        require(!ok && !mapped && bound == stock && err.find("reserve") != std::string::npos, "RAM guard");
    }
    pin_limit = true;
    require(!b.load(2, first, err) && !mapped && bound == stock && err.find("pin budget") != std::string::npos,
            "driver pin limit");
    pin_limit = false;
    refuse_map = true;
    require(!b.load(2, first, err) && !mapped && bound == stock && err == "refused mapping", "failed admission");
    refuse_map = false;
    require(b.load(2, first, err) && mapped && bound == stock, err);
    require(b.load(3, second, err) && mapped && bound == stock, err);
    require(b.select(2, err) && bound && Device::routed_bytes(*bound) != 0, "missing routed generation");
    const auto* active = bound;
    require(!b.unload(2, err) && !b.select(77, err) && bound == active, "active generation lost");
    failed_uploads = 1;
    const int before = binds;
    require(!b.select(3, err) && bound == active && binds == before + 2, "rollback did not restore old adapter");
    require(b.select(2, err) && binds == before + 2, "restored adapter was not remembered");
    failed_uploads = 2;
    require(!b.select(3, err) && err.find("restored") != std::string::npos && !bound, "lost rollback error");
    require(!b.unload(2, err) && !b.unload(3, err), "released a generation after incomplete bind");
    require(b.select(3, err) && bound && bound != active, "failed to recover");
    const auto factors = [](const Adapter* a) { return Device::bytes(*a) + Device::routed_bytes(*a); };
    // With trial-14 + OpenUncensored + nchapman, another nchapman exceeds 512 MiB by just 256 KiB.
    if (factors(stock) + factors(active) + 2 * factors(bound) > (512u << 20))
        require(!b.load(4, second, err) && err.find("budget") != std::string::npos && mapped,
                "registry budget admitted an oversized replacement");
    require(b.unload(2, err) && mapped, "released memory still in use");
    require(b.select(0, err) && !bound, "base rebind");
    require(b.unload(3, err) && !mapped, "last unload did not release mapped memory");
    require(b.select(1, err) && bound == stock, "unrelated generation did not survive");
    require(b.select(0, err) && b.unload(1, err), "ordinary teardown");
    require(Bank::late_vram() >= basalt::core::pin_mapping_bytes(Device::kRoutedBytes) &&
            Bank::host_headroom() > Device::kRoutedBytes + (512u << 20), "incomplete peak budget");
    layout(GGML_TYPE_MXFP8);
    require(b.load(4, second, err) && b.unload(4, err) && !mapped, "MXFP8 admission or teardown");
    Bank without_pool;
    require(without_pool.init(g, err, false) && !without_pool.load(5, first, err) &&
            err.find("--no-pool") != std::string::npos, "routed generation without expert pool");
}

void test_budget() {
    Fixtures f;
    const auto small = f.write(false);
    const auto large = f.write(false, 128); // ordinary: 128 * (512 + 2048) floats
    const auto expert = f.write(true);     // routed: 2.5 MiB, charged independently
    layout(GGML_TYPE_NVFP4);
    basalt::core::ModelGeometry g;
    std::string err;
    Bank b;
    require(Bank::ordinary_bytes(0) == Device::max_bytes() && Bank::ordinary_bytes(1) == (1u << 20), "arena size");
    require(!b.init(g, err, true, 106), "oversized reserve was silently clipped");
    require(b.init(g, err, true, 1) && b.select(0, err), "small reserve on base");
    require(b.load(1, small, err) && b.select(1, err) && bound, "small generation");
    const auto* active = bound;
    const int before = binds;
    require(!b.load(2, large, err) && err.find("1310720 bytes") != std::string::npos &&
            err.find("1048576 bytes") != std::string::npos && err.find("--lora-vram-mib 2") != std::string::npos,
            "missing reserve failure diagnosis");
    require(!b.select(2, err) && b.select(1, err) && bound == active && binds == before && !mapped, "failed admission side effects");
    require(b.load(2, expert, err) && b.select(2, err) && mapped, "charged routed weights to ordinary VRAM");
    require(b.select(0, err) && !bound && b.unload(2, err) && b.unload(1, err) && !mapped, "compact arena teardown");
}
}  // namespace

namespace basalt::core {
bool host_pin_budget(uint64_t& limit, std::string& why) {
    limit = 0;
    why = "injected limit";
    return pin_limit;
}
}  // namespace basalt::core

namespace basalt::models::qwen4exp::lora {
Device::~Device() = default;
bool Device::init(core::ModelGeometry&, std::string&, size_t reserve) {
    capacity_ = reserve ? reserve : max_bytes();
    ready_ = true;
    return true;
}
size_t Device::max_bytes() { return 105u << 20; }
size_t Device::overhead() { return 0; }
size_t Device::bytes(const Adapter& a) {
    size_t n = 0;
    for (const auto& p : a.projections) if (p.target != Target::ExpertDown) n += (p.a.size() + p.b.size()) * sizeof(float);
    return n;
}
size_t Device::routed_bytes(const Adapter& a) {
    size_t n = 0;
    for (const auto& p : a.projections) if (p.target == Target::ExpertDown) n += (p.a.size() + p.b.size()) * sizeof(float);
    return n;
}
bool Device::reserve_routed(std::string& err) {
    if (refuse_map) { err = "refused mapping"; return false; }
    require(!mapped, "duplicate mapped allocation");
    mapped = true;
    return true;
}
bool Device::release_routed(std::string&) {
    require(!bound || !routed_bytes(*bound), "released live factors");
    mapped = false;
    return true;
}
bool Device::bind(const Adapter* a, std::string& err) {
    ++binds;
    if (failed_uploads) {
        --failed_uploads;
        ready_ = false;
        bound = nullptr;
        err = "injected copy error";
        return false;
    }
    require(!a || bytes(*a) <= capacity_, "ordinary upload beyond reserve");
    require(!a || !routed_bytes(*a) || mapped, "routed bind before mapping");
    ready_ = true;
    bound = a;
    return true;
}
}  // namespace basalt::models::qwen4exp::lora

int main(int argc, char** argv) {
    try {
        if (!cpu::cpu_kernels_ok()) {
            std::puts("SKIP: no CPU expert kernels");
            return 77;
        }
        if (argc == 4) test(argv[1], argv[2], argv[3]);
        else {
            require(argc == 1, "expected no arguments or <ordinary> <routed-1> <routed-2>");
            Fixtures f;
            const auto routed = f.write(true);
            test(f.write(false), routed, routed);
        }
        test_budget();
        std::puts("LoRA bank: PEFT, arena admission, mapped lifetime and rollback OK (mock CUDA)");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4exp_lora_bank_test: %s\n", e.what());
        return 1;
    }
}
