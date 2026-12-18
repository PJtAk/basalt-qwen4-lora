// QSA, GDN and shared-expert LoRA parity on synthetic rows. Run with --bench to time the two kernels in a replayed graph.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace {
using namespace basalt::models::qwen4exp::lora;
namespace bits = basalt::kernels;

void require(bool ok, const std::string& msg) {
    if (!ok) {
        std::fprintf(stderr, "qsa_lora_parity: %s\n", msg.c_str());
        std::exit(1);
    }
}
void ck(cudaError_t status) {
    if (status != cudaSuccess) require(false, cudaGetErrorString(status));
}

template <class X> float input(X x) {
    if constexpr (std::is_same_v<X, float>) return x;
    else return bits::f32_from_f16(x);
}
template <class Y> float output(Y y) {
    if constexpr (std::is_same_v<Y, float>) return y;
    else return bits::f32_from_bf16(y);
}

template <class X, class Y>
void run(Device& d, int layer, Target target, int in, int out, int rows, int rank, bool bench) {
    std::string err;
    std::mt19937 rng(421 + rank + layer);
    std::uniform_real_distribution<float> random(-0.75f, 0.75f);
    std::vector<X> x(rows * in);
    std::vector<Y> base(rows * out), got(base.size()), solo(out);
    for (auto& f : x) {
        if constexpr (std::is_same_v<X, float>) f = random(rng);
        else f = bits::f16_from_f32(random(rng));
    }
    for (auto& f : base) {
        if constexpr (std::is_same_v<Y, float>) f = random(rng);
        else f = bits::bf16_from_f32(random(rng));
    }
    if constexpr (std::is_same_v<Y, float>) base[0] = -0.0f;
    else base[0] = 0x8000;
    const size_t ybytes = base.size() * sizeof(Y);
    X* dx = nullptr;
    Y* dy = nullptr;
    ck(cudaMalloc(&dx, x.size() * sizeof(X)));
    ck(cudaMalloc(&dy, ybytes));
    cudaStream_t cs{};
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    ck(cudaMemcpyAsync(dx, x.data(), x.size() * sizeof(X), cudaMemcpyHostToDevice, cs));
    require(d.bind(nullptr, err), err);

    require(!d.may_add(layer, target, cs), "unexpected active slot on base");
    // Capture on the base, before the first adapter exists. A, B and base must use this very same executable.
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    require(d.may_add(layer, target, cs), "base capture would prune adapter input");
    require(d.add(layer, target, dx, dy, rows, cs, err), err);
    ck(cudaStreamEndCapture(cs, &graph));
    ck(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    ck(cudaGraphDestroy(graph));
    auto replay = [&] {
        ck(cudaMemcpyAsync(dy, base.data(), ybytes, cudaMemcpyHostToDevice, cs));
        ck(cudaGraphLaunch(exec, cs));
        ck(cudaMemcpyAsync(got.data(), dy, ybytes, cudaMemcpyDeviceToHost, cs));
        ck(cudaStreamSynchronize(cs));
    };
    replay();
    require(!std::memcmp(base.data(), got.data(), ybytes), "stock capture changed output");

    for (int pass = 0; pass < 2; ++pass) {
        Adapter adapter;
        // A preceding factor pair exercises offsets in the shared weight arena.
        auto& pad = adapter.projections.emplace_back();
        pad.layer = layer == 15 ? 11 : 15;
        pad.target = Target::K;
        pad.rank = 1 + pass;
        pad.in = 2048;
        pad.out = 512;
        pad.scale = 1.0f;
        pad.a.assign(pad.rank * pad.in, 0.125f);
        pad.b.assign(pad.rank * pad.out, 0.25f);
        auto& p = adapter.projections.emplace_back();
        p.layer = layer;
        p.target = target;
        p.rank = pass ? (rank == 1 ? 7 : 1) : rank;
        p.in = in;
        p.out = out;
        p.scale = pass ? 0.375f : 1.25f;
        p.a.resize(in * p.rank);
        p.b.resize(out * p.rank);
        for (auto& f : p.a) f = random(rng) * 0.04f;
        for (auto& f : p.b) f = random(rng) * 0.04f;
        require(d.bind(&adapter, err), err);
        require(d.may_add(layer, target, cs), "missing active slot");
        replay();
        require(std::memcmp(base.data(), got.data(), ybytes) != 0, "active projection left output unchanged");

        double max_abs = 0, max_rel = 0;
        std::vector<double> z(p.rank);
        for (int row = 0; row < rows; ++row) {
            for (int r = 0; r < p.rank; ++r) {
                z[r] = 0;
                for (int i = 0; i < in; ++i) z[r] += (double) input(x[row * in + i]) * p.a[r * in + i];
            }
            for (int j = 0; j < out; ++j) {
                double sum = 0;
                for (int r = 0; r < p.rank; ++r) sum += z[r] * p.b[j * p.rank + r];
                const int k = row * out + j;
                const double ref = output(base[k]) + p.scale * sum;
                const double diff = std::abs(output(got[k]) - ref);
                const double rel = diff / std::max(std::abs(ref), 1e-12);
                max_abs = std::max(max_abs, diff);
                max_rel = std::max(max_rel, rel);
                const double rt = std::is_same_v<Y, float> ? 1e-5 : 0.004;
                require(diff <= 2e-6 + rt * std::abs(ref), "non-finite output or mismatch with FP64");
            }
        }
        // The last row, recomputed alone and eagerly, must match bit for bit.
        const int offset = (rows - 1) * out;
        ck(cudaMemcpyAsync(dy, base.data() + offset, out * sizeof(Y), cudaMemcpyHostToDevice, cs));
        require(d.add(layer, target, dx + (rows - 1) * in, dy, 1, cs, err), err);
        ck(cudaMemcpyAsync(solo.data(), dy, out * sizeof(Y), cudaMemcpyDeviceToHost, cs));
        ck(cudaStreamSynchronize(cs));
        require(!std::memcmp(solo.data(), got.data() + offset, out * sizeof(Y)), "row depends on window or position");
        std::printf("layer=%d %c %d->%d T=%d rank=%d max_abs=%.6g max_rel=%.6g",
                    layer, "QKVOGS"[(int) target], (int) sizeof(X) * 8, (int) sizeof(Y) * 8, rows, p.rank, max_abs, max_rel);
        if (bench) {
            cudaEvent_t a{}, b{};
            ck(cudaEventCreate(&a));
            ck(cudaEventCreate(&b));
            constexpr int reps = 50;
            ck(cudaEventRecord(a, cs));
            for (int k = 0; k < reps; ++k) ck(cudaGraphLaunch(exec, cs));
            ck(cudaEventRecord(b, cs));
            ck(cudaEventSynchronize(b));
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, a, b));
            const double us = ms * 1000.0 / reps;
            std::printf(" %.3f us, %.5f TFLOP/s", us, 2. * rows * (in + out) * p.rank / us / 1e6);
            ck(cudaEventDestroy(a));
            ck(cudaEventDestroy(b));
        }
        std::printf("\n");
        auto invalid = adapter;
        invalid.projections.front().rank = 129;
        require(!d.bind(&invalid, err), "accepted malformed rank");
        invalid = adapter;
        invalid.projections.front() = p;
        require(!d.bind(&invalid, err), "accepted duplicate target");
        p.layer = target == Target::SharedDown ? 40 : target == Target::GdnOut ? 3 : 0;
        require(!d.bind(&adapter, err), "accepted projection on incompatible layer");
        p.layer = target == Target::GdnOut ? (layer == 0 ? 1 : 0) : (layer == 3 ? 7 : 3);
        require(d.bind(&adapter, err), err);
        require(!d.may_add(layer, target, cs), "delta attached to another layer");
        replay();
        require(!std::memcmp(base.data(), got.data(), ybytes), "delta leaked to another layer");
    }
    require(d.bind(nullptr, err), err);
    replay();
    require(!std::memcmp(base.data(), got.data(), ybytes), "unbind did not restore base");
    ck(cudaGraphExecDestroy(exec));
    ck(cudaStreamDestroy(cs));
    ck(cudaFree(dx));
    ck(cudaFree(dy));
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && !std::strcmp(argv[1], "--bench");
    int n = 0;
    const auto status = cudaGetDeviceCount(&n);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice || (status == cudaSuccess && n == 0)) {
        std::printf("SKIP: CUDA GPU/driver unavailable\n");
        return 77;
    }
    ck(status);
    basalt::core::ModelGeometry g;
    g.n_layers = 40;
    g.n_embd = 2048;
    g.n_head = 16;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.ssm_state_size = 128;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 8192;
    g.ssm_value_dim = 4096;
    Device d;
    std::string err;
    require(d.init(g, err, 8 << 20), err);
    require(g.lora == &d, "missing engine binding");
    run<float, float>(d, 3, Target::Q, 2048, 8192, 5, 13, bench);
    run<float, float>(d, 7, Target::K, 2048, 512, 8, 1, bench);
    run<float, float>(d, 11, Target::V, 2048, 512, 2, 32, bench);
    run<float, float>(d, 39, Target::O, 4096, 2048, 1, 128, bench);
    run<uint16_t, float>(d, 19, Target::Q, 2048, 8192, 7, 64, bench);
    run<uint16_t, float>(d, 23, Target::K, 2048, 512, 257, 13, bench);
    run<uint16_t, float>(d, 27, Target::V, 2048, 512, 9, 8, bench);
    run<uint16_t, uint16_t>(d, 31, Target::Q, 2048, 8192, 8, 128, bench);
    run<uint16_t, uint16_t>(d, 35, Target::K, 2048, 512, 17, 7, bench);
    run<uint16_t, uint16_t>(d, 39, Target::V, 2048, 512, 11, 33, bench);
    run<uint16_t, uint16_t>(d, 3, Target::O, 4096, 2048, 33, 16, bench);
    run<float, float>(d, 0, Target::GdnOut, 4096, 2048, 1, 128, bench);
    run<float, float>(d, 38, Target::GdnOut, 4096, 2048, 8, 2, bench);
    run<uint16_t, uint16_t>(d, 17, Target::GdnOut, 4096, 2048, 257, 50, bench);
    run<float, float>(d, 39, Target::SharedDown, 512, 2048, 1, 128, bench);
    run<float, float>(d, 0, Target::SharedDown, 512, 2048, 8, 2, bench);
    run<uint16_t, uint16_t>(d, 23, Target::SharedDown, 512, 2048, 257, 50, bench);
    return 0;
}
