#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native Q6_K blocks, the FP16 product's)
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        // alpha and beta over the same rows: one launch reads them once
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    using models::qwen4exp::lora::Target;
    // The LoRA update adds into the BF16 output rows, which a TP=2 layer does not keep (it leaves FP32 partials for the
    // all-reduce): an adapter is refused with TP when the model loads, so adapt is never set there.
    const bool adapt = g.lora && m.tp_sync == nullptr && g.lora->may_add(v.layer(), Target::GdnOut, m.cs);
    if (!g.native_dense && !adapt) {
        // the norm writes ssm_out's int8 activations into the bound plane; under TP each token's scale is the full
        // row's (both ranks' heads), and the product's FP32 partial goes to the all-reduce
        void* plane = m.gemm.i8_plane();
        basalt::kernels::GdnRowAmaxHook hook;
        if (m.tp_sync != nullptr) {
            hook.buf = m.tp_amax;
            hook.rank = m.tp_sync->rank;
            hook.user = (void*) m.tp_sync;
            hook.exchange = tp_amax_exchange;
            basalt::kernels::gdn_row_amax_hook(&hook);
        }
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, (int8_t*) plane,
                            i8::plane_scales(plane, T, K));
        if (m.tp_sync != nullptr) basalt::kernels::gdn_row_amax_hook(nullptr);
        if (!defer_output(wo) && !dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
    } else {
        // The product's FP16 input rows: for native GGUF blocks the norm's BF16 rows as FP16 (yh); on an adapted INT8
        // layer the same rows kept in the retired qkv scratch, which the product then quantizes itself, so the base
        // projection sees the gated norm unchanged and the adapter reads the same rows.
        uint16_t* x = g.native_dense ? m.yn : m.qkv;
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, nullptr, nullptr, x);
        if (!dense_proj(m.gemm, g.native_dense, v, x, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
        if (adapt && !g.lora->add(v.layer(), Target::GdnOut, x, m.bo, T, m.cs, err)) return false;
    }
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
