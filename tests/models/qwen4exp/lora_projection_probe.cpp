// Scalar host probe for lora_reference.py. Exercise the real loader, not a second safetensors parser.
#include "basalt/models/qwen4exp/lora/peft.hpp"
#include "basalt/models/qwen4exp/lora/routed.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace basalt::models::qwen4exp::lora;

const char* name(Target target) {
    switch (target) {
        case Target::Q: return "q_proj";
        case Target::K: return "k_proj";
        case Target::V: return "v_proj";
        case Target::O: return "o_proj";
        case Target::GdnOut: return "linear_attn.out_proj";
        case Target::SharedDown: return "mlp.shared_expert.down_proj";
        case Target::ExpertDown: return "mlp.experts.down_proj";
    }
    return "unknown";
}

// Feed the production CPU helper every expert in a different order than PEFT stores it.
// The CPU path returns unweighted rows; the route coefficients belong to the subsequent mix.
bool routed(const Projection& p, std::ofstream& out) {
    constexpr int E = RoutedTable::experts;
    if (p.layer < 0 || p.layer >= RoutedTable::layers || p.in != 512 || p.out != 2048 || p.rank < 1 ||
        p.a.size() != (size_t) E * p.rank * p.in || p.b.size() != (size_t) E * p.rank * p.out) return false;
    std::vector<float> b_t(p.b.size());
    transpose_routed_b(p.b.data(), b_t.data(), p.rank, E);
    RoutedTable table{};
    table.slots[p.layer] = {p.a.data(), b_t.data(), p.scale, p.rank};
    std::vector<float> x(p.in), z(p.rank), y(p.out);
    for (int row = 0; row < E; ++row) {
        const auto d = table.expert(p.layer, (73 * row + 255) % E);
        if (d.rank != p.rank) return false;
        for (int i = 0; i < p.in; ++i) x[i] = float(((i + 3 * row) % 13) - 6) / 7.0f;
        std::fill(y.begin(), y.end(), 0.125f);
        d.shrink(x.data(), p.in, z.data());
        d.expand(z.data(), y.data(), 0, p.out / 3);
        d.expand(z.data(), y.data(), p.out / 3, p.out);
        out.write(reinterpret_cast<const char*>(y.data()), y.size() * sizeof(float));
    }
    return bool(out);
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    Adapter adapter;
    std::string err;
    if (!load_peft(argv[1], adapter, err)) {
        std::printf("load_peft: %s\n", err.c_str());
        return 1;
    }
    std::ofstream out(argv[2], std::ios::binary);
    for (const auto& p : adapter.projections) {
        std::printf("%d %s %d\n", p.layer, name(p.target), p.rank);
        if (p.target == Target::ExpertDown) {
            if (!routed(p, out)) return 2;
            continue;
        }
        std::vector<double> y(p.out, 0.125);
        for (int r = 0; r < p.rank; ++r) {
            double t = 0;
            for (int j = 0; j < p.in; ++j) t += p.a[r * p.in + j] * double((j % 13) - 6) / 7.0;
            for (int k = 0; k < p.out; ++k) y[k] += p.scale * t * p.b[k * p.rank + r];
        }
        out.write(reinterpret_cast<const char*>(y.data()), y.size() * sizeof(double));
    }
    out.close();
    return out ? 0 : 2;
}
