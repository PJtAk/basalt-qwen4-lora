#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd, bool gate_done) {
    // the shared expert and its scalar gate
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                    {{"ffn_gate_shexp.weight", wsg, m.sgate}, {"ffn_up_shexp.weight", wsu, m.sup}}, err, i8::Epilogue::StoreBF16))
        return false;
    using models::qwen4exp::lora::Target;
    // The adapter adds into the BF16 rows the product leaves, which a TP=2 layer does not keep (FP32 partials for the
    // combine): an adapter is refused with TP when the model loads, so adapt is never set there.
    const bool adapt = g.lora && m.tp_sync == nullptr && g.lora->may_add(v.layer(), Target::SharedDown, m.cs);
    if (!g.native_dense && !adapt) {
        // the SwiGLU straight into the down product's int8 activations; under TP scaled by the full row's amax (both
        // ranks' halves of the hidden width), the down product's FP32 partial left for the combine
        if (m.tp_sync != nullptr) {
            swiglu_pair_i8_tp(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs, SFF, m.tp_amax, m.tp_sync->rank, tp_amax_exchange,
                              (void*) m.tp_sync);
            if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.tp_bo32}}, err, i8::Epilogue::Store))
                return false;
        } else {
            swiglu_pair_i8(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs, SFF);
            if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.shared}}, err, i8::Epilogue::StoreBF16))
                return false;
        }
    } else {
        // native GGUF blocks, or an adapted layer: the SwiGLU's FP16 rows (over the gate's) against the dequantized or
        // quantized down, kept for the adapter as well
        swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, SFF, m.cs);
        if (!dense_proj(m.gemm, g.native_dense, v, m.sgate, T,
                        {{"ffn_down_shexp.weight", wsd, m.tp_sync != nullptr ? (void*) m.tp_bo32 : (void*) m.shared}}, err,
                        m.tp_sync != nullptr ? i8::Epilogue::Store : i8::Epilogue::StoreBF16))
            return false;
        // Both terms are still ungated. The combine applies sigmoid(m.sg) once, including gate_with_router.
        if (adapt && !g.lora->add(v.layer(), Target::SharedDown, m.sgate, m.shared, T, m.cs, err)) return false;
    }
    if (gate_done) return true;   // the router's launch computed the scalar gate
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
