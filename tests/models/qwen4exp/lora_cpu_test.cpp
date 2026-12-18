// The real verify-window dispatcher and CPU pool, with both a host plan and a device-published split.
// Every logical expert shares one packed blob: only its selected low-rank slice can distinguish the rows.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"
#include "basalt/models/qwen4exp/lora/routed.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
using basalt::models::qwen4exp::kA3b;
using basalt::models::qwen4exp::lora::RoutedTable;
constexpr int H = kA3b.embd, F = kA3b.ff, E = RoutedTable::experts, R = 2;
constexpr int T = cpu::MAXT + 1, K = 3;
constexpr float sentinel = 12345.25f;

void require(bool ok, const std::string& msg) {
    if (!ok) {
        std::fprintf(stderr, "qwen4exp_lora_cpu_test: %s\n", msg.c_str());
        std::exit(1);
    }
}

struct Source : basalt::core::ExpertSource {
    std::vector<uint8_t> data;
    const uint8_t* blob(int64_t, int64_t) override { return data.data(); }
};

void run(ggml_type type) {
    std::string err;
    cpu::NativeFmt f;
    require(cpu::native_fmt(type, type, H, F, f, err), err);
    const auto fmt = std::to_string(type) + " " + std::to_string(type) + " ";
    const auto text = "# experts v6:\n0 " + fmt + "0 " + std::to_string(f.bytes) +
                      "\n1 " + fmt + std::to_string(E * f.bytes) + " " + std::to_string(f.bytes) + "\n";
    require(cpu::expert_layout_load_text(text, 2, E, err, H, F), err);

    Source src;
    src.data.resize(f.bytes);
    std::mt19937 rng(802);
    std::uniform_real_distribution<float> random(-1, 1);
    const auto* tr = ggml_get_type_traits(type);
    std::vector<float> row(H);
    const auto fill = [&](uint8_t* w, int rows, int cols, std::size_t stride) {
        for (int i = 0; i < rows; ++i) {
            for (float& x : row) x = 0.04f * random(rng);
            tr->from_float_ref(row.data(), w + i * stride, cols);
        }
    };
    fill(src.data.data(), 2 * F, H, f.gu_row);
    fill(src.data.data() + f.down_off, H, F, f.d_row);
    if (type == GGML_TYPE_NVFP4) {
        const float tail[4] = {0.875f, 0.75f, 1.75f, 0};
        std::memcpy(src.data.data() + f.bytes - f.tail, tail, sizeof tail);
    }

    std::vector<float> x(H * T), a(E * R * F), b(E * H * R), b_t(E * R * H);
    for (float& v : x) v = random(rng);
    for (float& v : a) v = 0.05f * random(rng);
    for (float& v : b) v = 0.25f * random(rng);
    basalt::models::qwen4exp::lora::transpose_routed_b(b.data(), b_t.data(), R, E);
    RoutedTable table;
    constexpr float scale = 1.375f;
    table.slots[1] = {a.data(), b_t.data(), scale, R};
    require(table.expert(0, 0).rank == 0 && table.expert(1, E).rank == 0 && table.expert(-1, 0).rank == 0,
            "inactive or invalid row is live");

    cpu::ExpertPool pool(3);
    basalt::core::ExpertDispatch d;
    d.pool = &pool;
    d.src = &src;
    d.n_expert = E;
    int32_t ids[T * K], kinds[T * K];
    for (int t = 0; t < T; ++t) {
        ids[t*K] = E - 1;
        ids[t*K + 1] = t % 2 ? 3 : 0;
        ids[t*K + 2] = 108;
    }
    const auto dispatch = [&](int layer, int tokens, const float* input, const int32_t* routed) {
        d.layers = layer;
        std::vector<float> out(tokens * K * H, sentinel);
        basalt::core::expert_pool_dispatch_multi(d, input, routed, tokens, K, out.data());
        require(!d.failed, "expert dispatch failed");
        return out;
    };
    const auto base = dispatch(1, T, x.data(), ids);
    d.lora = &table;
    const auto all = dispatch(1, T, x.data(), ids);
    require(base != all, "active delta has no effect");
    double max_abs = 0, max_rel = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<uint8_t> input(f.act_bytes);
        cpu::native_quant_act(f, x.data() + t * H, input.data());
        const void* act = input.data();
        float ff[F];
        float* y = ff;
        cpu::native_gu_rows(f, src.data.data(), &act, 1, &y, 0, F);
        for (int i = t * K; i < (t + 1) * K; ++i) {
            double z[R]{};
            for (int r = 0; r < R; ++r)
                for (int j = 0; j < F; ++j) z[r] += (double) a[(ids[i] * R + r) * F + j] * ff[j];
            for (int j = 0; j < H; ++j) {
                double ref = base[i * H + j];
                for (int r = 0; r < R; ++r) ref += scale * z[r] * b[(ids[i] * H + j) * R + r];
                const double diff = std::abs(ref - all[i * H + j]);
                require(diff < 2e-6 + 2e-5 * std::abs(ref), "low-rank correction disagrees with FP64");
                max_abs = std::max(max_abs, diff);
                max_rel = std::max(max_rel, diff / std::max(1e-12, std::abs(ref)));
            }
        }
        const auto solo = dispatch(1, 1, x.data() + t * H, ids + t * K);
        require(std::equal(solo.begin(), solo.end(), all.begin() + t * K * H), "solo and grouped disagree");
    }

    // One slot moves between logical IDs; a host-planned GPU row is zero for the GPU to fill.
    std::vector<int32_t> slots(2 * E, -1);
    d.host_res = slots.data();
    for (int resident : {E - 1, 3}) {
        slots[E + resident] = 7;
        const auto mixed = dispatch(1, T, x.data(), ids);
        for (int i = 0; i < T * K; ++i)
            for (int j = i * H; j < (i + 1) * H; ++j)
                require(mixed[j] == (ids[i] == resident ? 0.0f : all[j]), "stale slot or double correction");
        slots[E + resident] = -1;
    }
    d.host_res = nullptr;
    basalt::core::GpuPlanSink sink;
    d.plan = &sink;
    sink.ext_kind = kinds;
    for (int i = 0; i < T * K; ++i) kinds[i] = (i + i / K) % 3 - 1;
    ids[T * K - 1] = -1;
    const auto mixed = dispatch(1, T, x.data(), ids);
    for (int i = 0; i < T * K; ++i)
        for (int j = i * H; j < (i + 1) * H; ++j)
            require(mixed[j] == (ids[i] < 0 ? 0.0f : kinds[i] < 0 ? all[j] : sentinel),
                    "device-planned split or dropped route changed the wrong row");

    d.plan = nullptr;
    ids[T * K - 1] = 108;
    require(dispatch(0, T, x.data(), ids) == base, "reused jobs leaked into another layer");
    table = {};
    require(dispatch(1, T, x.data(), ids) == base, "reused jobs leaked after unbind");
    std::printf("type=%s rows=%d max_abs=%.8g max_rel=%.8g\n", ggml_type_name(type), T * K, max_abs, max_rel);
}
}  // namespace

int main() {
    if (!cpu::cpu_kernels_ok()) {
        std::puts("SKIP: the CPU has neither AVX2 nor the Arm dot product");
        return 77;
    }
    run(GGML_TYPE_NVFP4);
    run(GGML_TYPE_MXFP8);
    return 0;
}
