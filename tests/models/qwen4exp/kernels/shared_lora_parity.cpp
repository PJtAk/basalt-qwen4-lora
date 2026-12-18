// Exercise the shared down projection through the actual one-token and verification paths.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace k = basalt::kernels;
using namespace basalt::models::qwen4exp;
using namespace basalt::models::qwen4exp::lora;
constexpr int N = kA3b.embd, F = kA3b.ff, T = 4, L = 3;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <class V>
struct Buffer {
    V* p{};
    size_t size;
    explicit Buffer(size_t n) : size(n) { ck(cudaMalloc(&p, size * sizeof(V))); }
    explicit Buffer(const std::vector<V>& data) : Buffer(data.size()) {
        ck(cudaMemcpy(p, data.data(), size * sizeof(V), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    std::vector<V> read() const {
        std::vector<V> out(size);
        ck(cudaMemcpy(out.data(), p, size * sizeof(V), cudaMemcpyDeviceToHost));
        return out;
    }
};

// Native int8 rows exercise the fused SwiGLU-down kernel; Q6_K fuses the scalar gate for single tokens.
std::vector<uint8_t> matrix(int type, int in, int out, std::mt19937& rng) {
    std::vector<uint8_t> w(k::native_mmvq_weight_bytes(type, in, out));
    auto fill = [&](size_t at, size_t count) {
        for (size_t i = 0; i < count; ++i) w[at + i] = uint8_t(int(rng() % 33) - 16);
    };
    if (type == k::kNativeI8Row) {
        fill(0, in * out);
        const float scale = 1.f / 256;
        for (int j = 0; j < out; ++j) std::memcpy(&w[in * out + j * 4], &scale, 4);
    } else if (type == 14) {
        const auto scale = k::f16_from_f32(1.f / 1024);
        for (size_t b = 0; b < w.size(); b += 210) {
            for (int i = 0; i < 192; ++i) w[b + i] = uint8_t(rng());
            for (int i = 192; i < 208; ++i) w[b + i] = uint8_t(int(rng() % 7) - 3);
            std::memcpy(&w[b + 208], &scale, 2);
        }
    } else {
        const auto scale = k::f16_from_f32(1.f / 256);
        for (size_t b = 0; b < w.size(); b += 34) {
            std::memcpy(&w[b], &scale, 2);
            fill(b + 2, 32);
        }
    }
    return w;
}

void run(Device& d, int type, cudaStream_t cs) {
    std::mt19937 rng(193 + type);
    std::uniform_real_distribution<float> rand(-1.f, 1.f);
    std::vector<float> x(T * N);
    for (auto& f : x) f = rand(rng);
    std::vector<uint16_t> gi(N, 0);
    gi[0] = k::bf16_from_f32(0.75f);
    for (int t = 0; t < T; ++t) x[t * N] = float(t) - 1.5f;
    Buffer<float> dx(x), gate(T * F), up(T * F), g(T);
    Buffer<uint16_t> dgi(gi);
    Buffer<uint8_t> wgate(matrix(type, N, F, rng)), wup(matrix(type, N, F, rng)), wdown(matrix(type, F, N, rng));
    Buffer<uint8_t> q(k::native_q8_1_bytes(N, T));
    Buffer<float> scratch(k::shared_expert_scratch_bytes(F) / sizeof(float));
    Buffer<float> raw(T * N), direct(T * N), single(T * N), multi(T * N), paired(T * N);
    k::NativeSharedWeights nw;
    nw.gate_type = nw.up_type = nw.down_type = type;
    nw.gate_data = wgate.p; nw.up_data = wup.p; nw.down_data = wdown.p; nw.q8_1 = q.p;
    nw.layer = L;
    auto rows = [&] {
        k::native_quantize_q8_1(dx.p, q.p, N, T, cs);
        k::shared_expert_multi_rows(T, nw, gate.p, up.p, raw.p, N, F, cs);
    };
    auto project = [&] {
        k::SForm f{};
        for (int t = 0; t < T; ++t) {
            k::shared_expert(nullptr, nullptr, f, nullptr, nullptr, nullptr, f, nullptr, nullptr, nullptr,
                             f, nullptr, nullptr, nullptr, dgi.p, scratch.p, direct.p + t * N, N, F, 32, cs, dx.p + t * N, &nw);
            k::shared_expert_multi(1, dx.p + t * N, nw, dgi.p, gate.p, up.p, g.p, single.p + t * N, N, F, cs);
        }
        k::shared_expert_multi(T, dx.p, nw, dgi.p, gate.p, up.p, g.p, multi.p, N, F, cs);
        // Use the gate logits already produced by the previous call, as in the paired router path.
        k::shared_expert_multi(T, dx.p, nw, nullptr, gate.p, up.p, g.p, paired.p, N, F, cs);
        rows();
    };
    project();
    ck(cudaStreamSynchronize(cs));
    const auto base = raw.read(), gated = multi.read(), gp = gate.read(), u = up.read();

    // Capture while unbound. Graph replay must honor both binding and unbinding without changing the base.
    nw.lora = &d;
    std::string err;
    require(d.bind(nullptr, err), err);
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    project();
    ck(cudaStreamEndCapture(cs, &graph));
    ck(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    ck(cudaGraphDestroy(graph));
    for (const int rank : {0, 2, 7, 0}) {
        Adapter a;
        auto& p = a.projections.emplace_back();
        p.layer = L; p.target = Target::SharedDown; p.rank = rank; p.in = F; p.out = N; p.scale = 0.875f;
        p.a.resize(F * rank); p.b.resize(N * rank);
        for (auto& f : p.a) f = rand(rng) * 0.125f;
        for (auto& f : p.b) f = rand(rng) * 0.125f;
        require(d.bind(rank ? &a : nullptr, err), err);
        ck(cudaGraphLaunch(exec, cs));
        ck(cudaStreamSynchronize(cs));
        const auto got = raw.read(), out = multi.read();
        require(out == single.read() && out == direct.read() && out == paired.read(), "verify/direct or gate mismatch");
        if (!rank) {
            require(!std::memcmp(base.data(), got.data(), got.size() * sizeof(float)), "unbound ungated output changed");
            require(!std::memcmp(gated.data(), out.data(), out.size() * sizeof(float)), "unbound gated output changed");
            continue;
        }
        require(got != base && out != gated, "shared delta was skipped");
        double ma = 0, mr = 0;
        auto check = [&](double value, double ref) {
            const double diff = std::abs(value - ref);
            ma = std::max(ma, diff);
            mr = std::max(mr, diff / std::max(1e-8, std::abs(ref)));
            require(diff <= 5e-6 * (1. + std::abs(ref)), "shared delta differs from post-SwiGLU FP64 reference");
        };
        for (int t = 0; t < T; ++t) {
            const double gate_scale = 1. / (1. + std::exp(-0.75 * x[t * N]));
            std::vector<double> z(rank, 0.);
            for (int i = 0; i < F; ++i) {
                const double v = gp[t * F + i];
                const double h = v / (1. + std::exp(-v)) * u[t * F + i];
                for (int r = 0; r < rank; ++r) z[r] += h * p.a[r * F + i];
            }
            for (int j = 0; j < N; ++j) {
                double delta = 0.;
                for (int r = 0; r < rank; ++r) delta += z[r] * p.b[j * rank + r];
                const int ix = t * N + j;
                const double expected = base[ix] + p.scale * delta;
                check(got[ix], expected);
                check(out[ix], gate_scale * expected);
            }
        }
        std::printf("shared LoRA type=%d T=%d rank=%d max_abs=%.6g max_rel=%.6g\n", type, T, rank, ma, mr);
    }
    ck(cudaGraphExecDestroy(exec));
}
}  // namespace

int main() try {
    int count = 0;
    const auto e = cudaGetDeviceCount(&count);
    if (e == cudaErrorInsufficientDriver || e == cudaErrorNoDevice || (e == cudaSuccess && !count)) {
        std::printf("SKIP: CUDA GPU/driver unavailable\n");
        return 77;
    }
    ck(e);
    basalt::core::ModelGeometry g;
    g.n_layers = 40; g.n_embd = kA3b.embd; g.n_head = kA3b.heads; g.hc_lr = kA3b.lr;
    g.n_expert = 256; g.n_ff = kA3b.ff; g.n_expert_used = 8;
    g.ssm_value_dim = kA3b.value(); g.ssm_v_heads = kA3b.gdn_v; g.ssm_conv_channels = kA3b.conv();
    Device d;
    std::string err;
    require(d.init(g, err, 1 << 20), err);
    cudaStream_t cs{};
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    for (int type : {k::kNativeI8Row, 8, 14}) run(d, type, cs);
    ck(cudaStreamDestroy(cs));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "shared_lora_parity: %s\n", e.what());
    return 1;
}
