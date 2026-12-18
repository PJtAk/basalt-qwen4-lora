// Qwen4 routed LoRA. Synthetic factors and a captured, mutable tier plan.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/kernels/routed_lora.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace basalt::models::qwen4exp::lora;
namespace bits = basalt::kernels;
constexpr int H = 2048, F = 512, E = 256, L = 17, P = 16;

void check(bool ok, const std::string& message) {
    if (!ok) {
        std::fprintf(stderr, "routed_lora_parity: %s\n", message.c_str());
        std::exit(1);
    }
}
void ck(cudaError_t s) {
    if (s != cudaSuccess) check(false, cudaGetErrorString(s));
}

struct Plan {
    int32_t resident[3]{0, 2, 4};
    int32_t pcie[2]{4, 6};
    int32_t groups[2]{2, 1};
    int32_t dst[P]{2, 9, 15, 6, 0, 10, 7, 3};
    int32_t ids[P]{37, 22, 1, -1, 202, 25, 255, -1, 45, 1, 37, 5, 6, 7, 8, 255};

    RoutedTiles tiles(int bus, bool bf) const {
        return {bus ? pcie : resident, groups + bus, dst, ids, P, bf};
    }
};

void plan_test() {
    Plan p;
    int dst, id;
    for (int pass = 0; pass < 2; ++pass) {
        int hits[P]{};
        for (int bus : {0, 1})
            for (int i = 0; i < P; ++i)
                if (p.tiles(bus, false).resolve(i, dst, id)) {
                    check((i >= 4) == (bus != 0), "entry assigned to the wrong GPU launch");
                    check(id == p.ids[dst] && dst == p.dst[i], "slot used as expert id");
                    ++hits[dst];
                }
        for (int i = 0; i < P; ++i)
            check(hits[i] == (i == 2 || i == 9 || i == 15 || i == 6 || (pass == 0 && (i == 0 || i == 10))),
                  "duplicate or missing GPU/PCIe row, or CPU row overwritten");
        p.groups[1] = 0;   // stale bounds are not a live group
        p.ids[2] = p.ids[9] = 214;
    }
    for (int bad : {-1, E}) {
        p.ids[2] = bad;
        check(!p.tiles(0, false).resolve(0, dst, id), "invalid or dropped expert selected");
        p.ids[2] = 37;
        p.dst[0] = bad;
        check(!p.tiles(0, false).resolve(0, dst, id), "invalid output selected");
        p.dst[0] = 2;
    }
    std::puts("PASS: resident, PCIe, CPU exclusion, empty groups, dropped IDs and new placement");
}

template<class T> struct Buffer {
    T* data = nullptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n * sizeof(T)) { ck(cudaMalloc(&data, bytes)); }
    ~Buffer() { cudaFree(data); }
    void put(const T* in) {
        ck(cudaMemcpy(data, in, bytes, cudaMemcpyHostToDevice));
        ck(cudaStreamSynchronize(nullptr));  // non-blocking replay must see pageable input
    }
    void get(T* out) { ck(cudaMemcpy(out, data, bytes, cudaMemcpyDeviceToHost)); }
};

std::mt19937 rng(72);
float sample() { return std::uniform_real_distribution<float>(-0.75f, 0.75f)(rng); }

Adapter make(int rank) {
    Adapter a;
    auto& p = a.projections.emplace_back();
    p.layer = L; p.target = Target::ExpertDown; p.rank = rank; p.in = F; p.out = H;
    p.scale = rank == 2 ? 1.75f : 0.625f;
    p.a.resize(E * F * rank); p.b.resize(E * H * rank);
    for (auto& f : p.a) f = sample() * 0.08f;
    for (auto& f : p.b) f = sample() * 0.08f;
    return a;
}

struct Error {
    double max_abs = 0, max_rel = 0;
    template<class X, class Y, class Base>
    void compare(const Projection& p, int id, X x, Y got, Base base, bool bf = false) {
        std::vector<double> z(p.rank);
        for (int r = 0; r < p.rank; ++r)
            for (int i = 0; i < F; ++i)
                z[r] += (double) x(i) * p.a[(id * p.rank + r) * F + i];
        for (int j = 0; j < H; ++j) {
            double dot = 0;
            for (int r = 0; r < p.rank; ++r) dot += z[r] * p.b[(id * H + j) * p.rank + r];
            const double ref = base(j) + p.scale * dot;
            const double diff = std::abs(got(j) - ref);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(std::abs(ref), 1e-12));
            check(diff <= 2e-6 + (bf ? 0.004 : 1e-5) * std::abs(ref), "mismatch with independent FP64 reference");
        }
    }
};

void decode(Device& d, bool bf, bool bench) {
    Plan p;
    Buffer<Plan> plan(1);
    Buffer<uint16_t> h(P * F);
    Buffer<float> y(P * H);
    std::vector<float> base(P * H), got(base.size()), solo(base.size());
    std::vector<uint16_t> x(P * F);
    for (auto& v : base) v = sample();
    for (auto& v : x) v = bf ? bits::bf16_from_f32(sample()) : bits::f16_from_f32(sample());
    auto unpack = [&](int e, int i) {
        const uint16_t b = x[e * F + bits::xt::xh_pos(i)];
        return bf ? bits::f32_from_bf16(b) : bits::f32_from_f16(b);
    };
    h.put(x.data());
    plan.put(&p);
    std::string err;
    check(d.bind(nullptr, err), err);
    cudaStream_t cs{};
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    for (int bus : {0, 1}) {
        const Plan* q = plan.data;
        RoutedTiles t{bus ? q->pcie : q->resident, q->groups + bus, q->dst, q->ids, P, bf};
        check(add_routed_tiles(d.routed_slot(L), t, h.data, y.data, cs, err), err);
    }
    ck(cudaStreamEndCapture(cs, &graph));
    ck(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    ck(cudaGraphDestroy(graph));
    for (int rank : {0, 2, 7, 0}) {
        Adapter a;
        if (rank == 7) {
            p.ids[2] = p.ids[9] = 214;  // same grouped slot, different logical expert
            p.groups[1] = 0;
            plan.put(&p);
        }
        if (rank) a = make(rank);
        check(d.bind(rank ? &a : nullptr, err), err);
        auto input = base;
        if (rank) {
            // A CPU-owned row was already adjusted on the host. It must remain bitwise unchanged by the graph.
            auto cpu = d.routed_host().expert(L, p.ids[4]);
            check(cpu.rank == rank, "host binding missing");
            std::vector<float> z(rank), xcpu(F);
            for (int j = 0; j < F; ++j) xcpu[j] = unpack(11, j);
            cpu.shrink(xcpu.data(), F, z.data());
            cpu.expand(z.data(), input.data() + 4 * H, 0, H);
        }
        y.put(input.data());
        ck(cudaGraphLaunch(exec, cs));
        ck(cudaStreamSynchronize(cs));
        y.get(got.data());
        Error delta;
        for (int row = 0; row < P; ++row) {
            int e = 0;
            const int live = rank ? (p.groups[1] ? 6 : 4) : 0;
            while (e < live && p.dst[e] != row) ++e;
            if (e == live) {
                check(!std::memcmp(&input[row * H], &got[row * H], H * sizeof(float)), "unselected pair modified");
                continue;
            }
            delta.compare(a.projections[0], p.ids[row], [&](int i) { return unpack(e, i); },
                          [&](int i) { return got[row * H + i]; }, [&](int i) { return base[row * H + i]; });
        }
        if (!rank) continue;
        // The same pair in a one-token window. The other seven picks are on the CPU.
        Plan single = p;
        single.groups[0] = 1; single.resident[1] = 1;
        plan.put(&single);
        const Plan* q = plan.data;
        RoutedTiles narrow{q->resident, q->groups, q->dst, q->ids, P / 2, bf};
        y.put(base.data());
        check(add_routed_tiles(d.routed_slot(L), narrow, h.data, y.data, cs, err), err);
        ck(cudaStreamSynchronize(cs));
        y.get(solo.data());
        check(!std::memcmp(&solo[2 * H], &got[2 * H], H * sizeof(float)), "pair depends on window width");
        plan.put(&p);
        std::printf("decode bf16=%d rank=%d max_abs=%.6g max_rel=%.6g", bf, rank, delta.max_abs, delta.max_rel);
        if (bench) {
            cudaEvent_t begin{}, end{};
            ck(cudaEventCreate(&begin)); ck(cudaEventCreate(&end));
            ck(cudaEventRecord(begin, cs));
            for (int i = 0; i < 50; ++i) ck(cudaGraphLaunch(exec, cs));
            ck(cudaEventRecord(end, cs)); ck(cudaEventSynchronize(end));
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, begin, end));
            double us = ms * 1000.0 / 50;
            std::printf(" %.3f us, %.5f TFLOP/s", us, 2. * (p.groups[1] ? 6 : 4) * (F + H) * rank / us / 1e6);
            ck(cudaEventDestroy(begin)); ck(cudaEventDestroy(end));
        }
        std::puts("");
    }
    ck(cudaGraphExecDestroy(exec)); ck(cudaStreamDestroy(cs));
}

void prompt(Device& d, PromptRows kind) {
    constexpr int rows = 9;
    const bool fp16 = kind == PromptRows::F16;
    const bool x32 = kind == PromptRows::F32;
    const bool y16 = kind == PromptRows::BF16ToBF16;
    const int32_t offsets[4]{2, 6, 6, 8};
    const float tail[3]{0.375f, 0.f, 1.75f};   // the zero belongs to an unrouted expert
    Buffer<int32_t> bounds(4), status(1);
    Buffer<float> scales(3), x(rows * F), y(rows * H);
    Buffer<uint16_t> xh(rows * F), yh(rows * H);
    std::vector<float> act(rows * F), base(rows * H), got(base.size());
    std::vector<uint16_t> act16(act.size()), base16(base.size()), got16(got.size());
    for (size_t i = 0; i < act.size(); ++i) {
        float v = sample();
        act16[i] = fp16 ? bits::f16_from_f32(v) : bits::bf16_from_f32(v);
        act[i] = x32 ? v : fp16 ? bits::f32_from_f16(act16[i]) : bits::f32_from_bf16(act16[i]);
    }
    for (size_t i = 0; i < base.size(); ++i) {
        base[i] = sample();
        base16[i] = bits::bf16_from_f32(base[i]);
        if (y16) base[i] = bits::f32_from_bf16(base16[i]);
    }
    int32_t bad = 0;
    status.put(&bad); bounds.put(offsets); scales.put(tail);
    x.put(act.data()); xh.put(act16.data()); y.put(base.data()); yh.put(base16.data());
    RoutedPrompt p;
    p.rows = fp16 ? rows : 6;
    p.n = fp16 ? 1 : 3;
    p.bounds = fp16 ? nullptr : bounds.data;
    p.h_start = x32 ? 2 : 0;
    p.expert[0] = 241; p.expert[1] = 1; p.expert[2] = 77;
    if (!fp16) for (int q = 0; q < p.n; ++q) p.down_scale[q] = scales.data + q;
    p.bad_scale = status.data;
    auto adapter = make(2);
    std::string err;
    check(d.bind(&adapter, err), err);
    auto launch = [&] {
        const void* input = x32 ? static_cast<void*>(x.data) : static_cast<void*>(xh.data);
        void* output = y16 ? static_cast<void*>(yh.data) : static_cast<void*>(y.data);
        check(add_routed_prompt(d.routed_slot(L), p, input, output, kind, nullptr, err), err);
        status.get(&bad);
    };
    launch();
    check(!bad, "read the scale of an unselected expert");
    if (y16) {
        yh.get(got16.data());
        for (size_t i = 0; i < got.size(); ++i) got[i] = bits::f32_from_bf16(got16[i]);
    } else y.get(got.data());
    Error delta;
    for (int row = 0; row < rows; ++row) {
        if (!fp16 && (row < 2 || row >= 8)) {
            check(!std::memcmp(&base[row * H], &got[row * H], H * sizeof(float)), "modified another group's prompt row");
            continue;
        }
        const int q = !fp16 && row >= 6 ? 2 : 0;
        delta.compare(adapter.projections[0], p.expert[q], [&](int i) {
            return (double) act[(row - p.h_start) * F + i] / (fp16 ? 1.f : tail[q]);
        }, [&](int i) { return got[row * H + i]; }, [&](int i) { return base[row * H + i]; }, y16);
    }
    std::printf("prompt kind=%d max_abs=%.6g max_rel=%.6g\n", (int) kind, delta.max_abs, delta.max_rel);
    if (!fp16) {
        p.down_scale[0] = scales.data + 1;
        launch();
        check(bad, "accepted an unusable packed down scale");
    }
    check(d.bind(nullptr, err), err);
}
}  // namespace

int main(int argc, char** argv) {
    plan_test();
    if (argc > 1 && !std::strcmp(argv[1], "--plan-only")) return 0;
    const bool bench = argc > 1 && !std::strcmp(argv[1], "--bench");
    int n = 0;
    const auto status = cudaGetDeviceCount(&n);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice || (status == cudaSuccess && n == 0)) {
        std::puts("SKIP: CUDA GPU/driver unavailable");
        return 77;
    }
    ck(status);
    basalt::core::ModelGeometry g;
    g.n_layers = 40; g.n_embd = H; g.n_head = 16; g.hc_lr = 256;
    g.n_expert = E; g.n_expert_used = 8; g.n_ff = F;
    g.ssm_state_size = 128; g.ssm_v_heads = 32; g.ssm_value_dim = 4096; g.ssm_conv_channels = 8192;
    Device d;
    std::string err;
    check(d.init(g, err, 48u << 20), err);
    for (bool bf : {false, true}) decode(d, bf, bench);
    for (auto k : {PromptRows::F32, PromptRows::F16, PromptRows::BF16, PromptRows::BF16ToBF16}) prompt(d, k);
}
