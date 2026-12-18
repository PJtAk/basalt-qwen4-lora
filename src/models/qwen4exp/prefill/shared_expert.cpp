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
    const bool adapt = g.lora && g.lora->may_add(v.layer(), Target::SharedDown, m.cs);
    // Materialize the down input once for LoRA and the base (which may quantize it). Without either
    // consumer of FP16 rows, keep the direct SwiGLU-to-int8 path.
    const bool keep_rows = g.native_dense || adapt;
    if (keep_rows) swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, SFF, m.cs);
    else swiglu_pair_i8(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs);
    if (!dense_proj(m.gemm, g.native_dense, v, keep_rows ? m.sgate : nullptr, T,
                    {{"ffn_down_shexp.weight", wsd, m.shared}}, err, i8::Epilogue::StoreBF16))
        return false;
    // Both terms are still ungated. The combine applies sigmoid(m.sg) once, including gate_with_router.
    if (adapt && !g.lora->add(v.layer(), Target::SharedDown, m.sgate, m.shared, T, m.cs, err)) return false;
    if (gate_done) return true;   // the router's launch computed the scalar gate
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
