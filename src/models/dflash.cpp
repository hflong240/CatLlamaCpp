#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache-iswa.h"

#include <cmath>
#include <stdexcept>
#include <string>

// DFlash / DSpark draft models: a small block-diffusion transformer that reads target
// features through an encoder and injects them into a sliding-window KV cache.

void llama_model_dflash::load_arch_hparams(llama_model_loader & ml) {
    backbone = BACKBONE_DSV41;
    ml.get_key(LLM_KV_EMBEDDING_SCALE,       hparams.f_embedding_scale, false);
    ml.get_key(LLM_KV_ATTENTION_SCALE,       hparams.f_attention_scale, false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_SCALE, hparams.f_attn_value_scale, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LOGIT_SCALE,           hparams.f_logit_scale, false);
    const bool has_softcap = ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    hparams.llm_ffn_op = LLM_FFN_SILU;

    // drafts for M-RoPE targets carry degenerate sections [n_rot/2, 0, 0, 0]
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);

    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE, hparams.dflash_block_size, false);
    if (hparams.dflash_block_size < 2) {
        throw std::runtime_error("dflash block_size must be >= 2");
    }

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false)) {
        throw std::runtime_error("dflash model requires 'target_layers' in GGUF metadata");
    }
    if (target_layer_ids.empty() || hparams.n_embd == 0 || target_layer_ids.size() > INT32_MAX / hparams.n_embd) {
        throw std::runtime_error("dflash: invalid encoder input width");
    }
    hparams.n_embd_inp_enc_impl = (uint32_t) target_layer_ids.size() * hparams.n_embd;

    std::string layers;
    const char * sep = "";
    for (const auto id : target_layer_ids) {
        layers += sep;
        layers += std::to_string(id);
        sep = ", ";
    }
    LLAMA_LOG_INFO("%s: dflash extract_layers = [%s]\n", __func__, layers.c_str());

    const bool has_markov   = ml.get_tensor_meta("markov_w1.weight")       != nullptr;
    const bool has_ctx_mix  = ml.get_tensor_meta("blk.0.ctx_mix.weight")   != nullptr;
    ml.get_key("dflash.sample_from_anchor", sample_from_anchor, false);

    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult, false);
    if (hparams.dsv4_hc_mult == 0) {
        backbone = BACKBONE_DENSE;

        if (ml.get_tensor_meta("selector_hidden.weight") && !has_markov && !has_ctx_mix) {
            ml.get_key(LLM_KV_DFLASH_CONV_KERNEL_SIZE, hparams.dflash_conv_kernel_size);
            ml.get_key(LLM_KV_DFLASH_CONV_GROUP_SIZE,  hparams.dflash_conv_group_size);
            ml.get_key(LLM_KV_DFLASH_SELECTOR_RANK,    hparams.dflash_selector_rank);
            ml.get_key(LLM_KV_DFLASH_SELECTOR_TOP_K,   hparams.dflash_selector_top_k);
            ml.get_key(LLM_KV_DFLASH_SELECTOR_SOFTCAP_AFTER_CORRECTION, hparams.dflash_softcap_post, false);
            if (!has_softcap) {
                hparams.f_final_logit_softcapping = 0.0f;
            }
            sample_from_anchor = false;
        } else {
            ml.get_key(LLM_KV_DFLASH_HAS_MARKOV_CONTEXT, hparams.dspark_f_rnn, false);
            if (!has_markov || !has_ctx_mix || !hparams.dspark_f_rnn) {
                throw std::runtime_error("dflash: expected a dense DSpark or DFlash2 draft");
            }
        }

        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
        if (hparams.n_swa == 0) {
            throw std::runtime_error("dflash: dense backbone expects a sliding window");
        }
        ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

        type = LLM_TYPE_UNKNOWN;
        return;
    }

    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,                hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,             hparams.n_swa);
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,           hparams.n_ff_exp);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,                  hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,                 hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,                  hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                   hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,              hparams.swiglu_clamp_exp, hparams.n_layer_all);
    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,       hparams.swiglu_clamp_shexp, hparams.n_layer_all, 0)) {
        hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
    }
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINGLE_PASS,         hparams.dsv4_hc_single_pass, false);
    ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS,            hparams.dsv4_compress_ratios, false);

    if (hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
        throw std::runtime_error("dflash DSV4 draft expects sqrtsoftplus MoE scoring");
    }
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (hparams.dsv4_compress_ratios[il] != 0) {
            throw std::runtime_error("dflash DSV4 draft expects uncompressed attention on all stages");
        }
    }

    GGML_ASSERT(hparams.n_swa > 0);
    if (hparams.dsv4_hc_single_pass) {
        // the block sees the main-KV ring through the mask row of its first query
        hparams.n_swa += 1;
    }
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        hparams.is_swa_impl[il] = true;
    }
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_dflash::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_inp = hparams.n_embd_inp_enc();

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    output   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    const int fc_flags = backbone == BACKBONE_DENSE && hparams.dspark_f_rnn ? TENSOR_NOT_REQUIRED : 0;
    fc              = create_tensor(tn(LLM_TENSOR_FC,              "weight"), { n_embd_inp, n_embd }, fc_flags);
    fc_s            = create_tensor(tn(LLM_TENSOR_FC,              "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
    output_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), { n_embd }, fc_flags);
    output_norm     = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,     "weight"), { n_embd }, 0);

    const struct ggml_tensor * markov_meta = ml->get_tensor_meta("markov_w1.weight");
    if (markov_meta) {
        const int64_t rank = markov_meta->ne[0];

        dspark_markov_w1   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1, "weight"), { rank, n_vocab }, 0);
        dspark_markov_w2   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { rank, n_vocab }, 0);
        dspark_markov_w2_s = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        dspark_markov_w2_b = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "bias"),   { n_vocab }, TENSOR_NOT_REQUIRED);

        dspark_conf_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "weight"), { n_embd + rank, 1 }, TENSOR_NOT_REQUIRED);
        dspark_conf_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "bias"),   { 1 },             TENSOR_NOT_REQUIRED);

        LLAMA_LOG_INFO("%s: dflash with DSpark markov head (rank = %lld)\n", __func__, (long long) rank);
    } else if (backbone == BACKBONE_DENSE) {
        load_tensors_dflash2();
    } else {
        throw std::runtime_error("dflash: missing DSpark markov head");
    }

    if (backbone == BACKBONE_DENSE) {
        const int64_t rank = hparams.dspark_f_rnn ? (int64_t) ml->get_tensor_meta("markov_w1.weight")->ne[0] : 0;
        const int64_t n_target = hparams.n_embd_inp_enc() / n_embd;

        if (hparams.dspark_f_rnn) {
            const int64_t n_joint = 2*n_embd + 2*rank;
            dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"), { n_joint, 3*rank }, 0);
            dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"),   { 3*rank },           0);

            dspark_markov_ctx_mix  = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_MIX,  "weight"), { n_target }, 0);
            dspark_markov_ctx_norm = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_NORM, "weight"), { n_embd },   0);
        }

        dspark_mask_embd = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight"), { n_embd, hparams.dflash_block_size - 1 }, TENSOR_NOT_REQUIRED);
        tok_norm         = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), { n_embd }, TENSOR_NOT_REQUIRED);

        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), { n_embd, n_embd_head_k * n_head }, 0);
            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), { n_embd, n_embd_k_gqa }, 0);
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), { n_embd, n_embd_v_gqa }, 0);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);

            if (hparams.dspark_f_rnn) {
                // per-layer context K/V from this layer's own mix of the target features
                layer.dflash_ctx_mix         = create_tensor(tn(LLM_TENSOR_DFLASH_CTX_MIX,         "weight", i), { n_target }, 0);
                layer.dflash_ctx_norm        = create_tensor(tn(LLM_TENSOR_DFLASH_CTX_NORM,        "weight", i), { n_embd }, 0);
                layer.dflash_wk_ctx          = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_K_CTX,      "weight", i), { n_embd, n_embd_k_gqa }, 0);
                layer.dflash_wv_ctx          = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_V_CTX,      "weight", i), { n_embd, n_embd_v_gqa }, 0);
                layer.dflash_attn_k_ctx_norm = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_K_CTX_NORM, "weight", i), { n_embd_head_k }, 0);
            }

            layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
        }

        return;
    }

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp;
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t n_embd_head     = hparams.n_embd_head_k();
    const int64_t o_groups        = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult         = hparams.dsv4_hc_mult;
    const int64_t hc_dim          = hc_mult * n_embd;
    const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), { n_embd }, 0);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), { n_head }, 0);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), { n_embd, q_lora_rank }, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), { q_lora_rank }, 0);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), { q_lora_rank, n_head * n_embd_head }, 0);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), { n_embd, n_embd_head }, 0);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), { n_embd_head }, 0);
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), { n_head * n_embd_head / o_groups, o_lora_rank * o_groups }, 0);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), { o_groups * o_lora_rank, n_embd }, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), { hc_dim, hc_mix_dim }, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), { hc_mix_dim }, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), { 3 }, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), { hc_dim, hc_mix_dim }, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), { hc_mix_dim }, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), { 3 }, 0);

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), { n_embd, n_expert }, 0);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), { n_expert }, 0);
        layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), { n_embd }, 0);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), { n_embd,   n_ff_exp, n_expert }, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), { n_ff_exp, n_embd,   n_expert }, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), { n_embd,   n_ff_exp, n_expert }, 0);

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), { n_embd,                     n_ff_exp * n_expert_shared }, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), { n_ff_exp * n_expert_shared, n_embd                     }, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), { n_embd,                     n_ff_exp * n_expert_shared }, 0);
    }
}

// multiply by the cache's Hadamard rotation constants (same as ggml_mul_mat_aux in llama-graph.cpp)
static ggml_tensor * dflash_mul_mat_rot(ggml_context * ctx0, ggml_tensor * cur, ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;
    if (!ggml_is_contiguous(cur)) {
        res = ggml_cont_2d(ctx0, cur, n, ggml_nelements(cur)/n);
    } else {
        res = ggml_reshape_2d(ctx0, cur, n, ggml_nelements(cur)/n);
    }
    res = ggml_mul_mat(ctx0, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);

    return ggml_reshape_4d(ctx0, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
}

// split the rope dims off the tail where ggml_rope_set_offset would rotate
static ggml_tensor * dflash_rope(
        ggml_context * ctx0, ggml_tensor * t, ggml_tensor * pos,
        int64_t n_rot, int64_t n_nope, int rope_type, float freq_base) {
    ggml_tensor * nope;
    ggml_tensor * pe;
    if (ggml_n_dims(t) <= 2) {
        nope = ggml_view_2d(ctx0, t, n_nope, t->ne[1], t->nb[1], 0);
        pe   = ggml_view_2d(ctx0, t, n_rot,  t->ne[1], t->nb[1], (size_t) n_nope*ggml_element_size(t));
    } else {
        nope = ggml_view_3d(ctx0, t, n_nope, t->ne[1], t->ne[2], t->nb[1], t->nb[2], 0);
        pe   = ggml_view_3d(ctx0, t, n_rot,  t->ne[1], t->ne[2], t->nb[1], t->nb[2],
                (size_t) n_nope*ggml_element_size(t));
    }

    pe = ggml_rope_ext(ctx0, pe, pos, nullptr, n_rot, rope_type, 0, freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    return ggml_concat(ctx0, nope, pe, 0);
}

static ggml_tensor * dflash_derope(
        ggml_context * ctx0, ggml_tensor * t, ggml_tensor * pos,
        int64_t n_rot, int64_t n_nope, int64_t n_head, int64_t n_tokens,
        int rope_type, float freq_base) {
    ggml_tensor * out_nope = ggml_view_3d(ctx0, t, n_nope, n_head, n_tokens, t->nb[1], t->nb[2], 0);
    ggml_tensor * out_pe   = ggml_view_3d(ctx0, t, n_rot,  n_head, n_tokens, t->nb[1], t->nb[2],
            (size_t) n_nope*ggml_element_size(t));

    out_pe = ggml_rope_ext_back(ctx0, out_pe, pos, nullptr, n_rot, rope_type, 0, freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    return ggml_concat(ctx0, out_nope, out_pe, 0);
}

// DSpark markov + confidence heads. The base logits are biased per block position with
// w2 @ w1[prev]; the chain is greedy in-graph (the block sampler picks the final tokens).
static void build_dspark_markov_head(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * tokens) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = *g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    GGML_ASSERT(w1 && w2 && "DSpark markov weights not loaded");

    const bool has_conf = model.dspark_conf_proj != nullptr;

    ggml_tensor * base = res.t_logits;
    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = base->ne[1];

    const int64_t block_size = g.hparams.dflash_block_size;
    GGML_ASSERT(block_size > 0);

    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tok % n_blocks == 0 && "DSpark markov head requires equal-size blocks");

    const int64_t block_drafts = n_tok / n_blocks;
    if (block_drafts > block_size) {
        return;
    }

    // anchor token (committed last) of every block: token 0 of each block
    const size_t token_stride = (size_t) block_drafts * tokens->nb[0];
    const size_t base_stride  = (size_t) block_drafts * base->nb[1];

    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    // a bonus anchor slot is not a prediction slot
    const int64_t i_draft_beg = 0;

    ggml_tensor * cat      = nullptr;
    ggml_tensor * cat_conf = nullptr;

    const float softcap = g.hparams.f_final_logit_softcapping;

    for (int64_t i = i_draft_beg; i < block_drafts; ++i) {
        ggml_tensor * markov = ggml_get_rows(ctx0, w1, prev); // [rank, n_blocks]

        ggml_tensor * bias = g.build_lora_mm(w2, markov, model.dspark_markov_w2_s);
        if (model.dspark_markov_w2_s == nullptr && w2->ne[1] != n_vocab) {
            GGML_ABORT("dflash: markov_w2 has an unexpected vocabulary size");
        }

        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, i*base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);
        if (softcap > 0.0f) {
            col = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, col, 1.0f/softcap)), softcap);
        }

        cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;

        if (has_conf) {
            ggml_tensor * conf_inp = res.t_embd;
            ggml_tensor * conf_i = ggml_view_2d(ctx0, conf_inp, conf_inp->ne[0], n_blocks,
                    (size_t) block_drafts * conf_inp->nb[1], i*conf_inp->nb[1]);
            ggml_tensor * feat = ggml_concat(ctx0, ggml_cont(ctx0, conf_i), markov, 0);
            ggml_tensor * conf = ggml_mul_mat(ctx0, model.dspark_conf_proj, feat);
            if (model.dspark_conf_proj_b) {
                conf = ggml_add(ctx0, conf, model.dspark_conf_proj_b);
            }
            conf = ggml_sigmoid(ctx0, conf);

            cat_conf = cat_conf ? ggml_concat(ctx0, cat_conf, conf, 1) : conf;
        }

        if (i + 1 < block_drafts) {
            prev = ggml_argmax(ctx0, col);
        }
    }

    // cat is position-major; restore the ubatch block-major order
    ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3));
    out = ggml_reshape_2d(ctx0, out, n_vocab, n_tok);

    if (has_conf) {
        ggml_tensor * conf = ggml_reshape_3d(ctx0, cat_conf, 1, n_blocks, block_drafts);
        conf = ggml_cont(ctx0, ggml_permute(ctx0, conf, 0, 2, 1, 3));
        conf = ggml_reshape_2d(ctx0, conf, 1, n_tok);
        conf = ggml_repeat(ctx0, conf, res.t_embd);
        res.t_h_nextn = conf;
        ggml_build_forward_expand(g.gf, conf);
    }

    res.t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

llama_model_dflash::graph_dsv41::graph_dsv41(const llama_model & model, const llm_graph_params & params)
    : llama_model_deepseek41::graph(params), model(model) {
    const int64_t n_embd_inp       = hparams.n_embd_inp_enc();
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    GGML_ASSERT(hparams.dsv4_hc_single_pass);

    // remote dflash drafts receive the target embeddings after the context is
    // created; build a minimal reserve graph until then
    if (ubatch.token && model.tok_embd == nullptr && model.tok_embd_ext == nullptr && cparams.ctx_other == nullptr) {
        ggml_tensor * cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(cur);
        ggml_set_output(cur);

        res->t_embd = cur;

        ggml_build_forward_expand(gf, cur);
        return;
    }

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_kv_iswa * inp_attn = build_attn_inp_kv_iswa();

    GGML_ASSERT(ubatch.token || ubatch.embd);

    if (ubatch.embd) {
        // injection: fuse target features and write the shared latent KV into the ring
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);
        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, n_tokens);
        ggml_set_input(inp->embd);

        ggml_tensor * inp_target = inp->embd;
        res->add_input(std::move(inp));

        ggml_tensor * inp_g = build_lora_mm(model.fc, inp_target, model.fc_s);
        inp_g = build_norm(inp_g, model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = dflash_rope(ctx0, kv, inp_pos, n_embd_head_rope, n_embd_head_nope, rope_type, freq_base);
            cb(kv, "kv_injected", il);

            ggml_tensor * k_cur = kv;
            ggml_tensor * v_cur = kv;
            if (inp_attn->self_k_rot_swa) {
                k_cur = dflash_mul_mat_rot(ctx0, k_cur, inp_attn->self_k_rot_swa);
            }
            if (inp_attn->self_v_rot_swa) {
                v_cur = dflash_mul_mat_rot(ctx0, v_cur, inp_attn->self_v_rot_swa);
            }

            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, k_cur, inp_attn->get_k_idxs_swa(), il));
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_v(ctx0, v_cur, inp_attn->get_v_idxs_swa(), il));
        }

        res->t_embd = inp_g;
        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    ggml_tensor * tok_embd = model.tok_embd ? model.tok_embd : model.tok_embd_ext;
    GGML_ASSERT(tok_embd != nullptr);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);
    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;
    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    res->add_input(std::move(inp));
    cb(inpL, "inp_noise_embd", -1);

    const int64_t hc            = hparams.dsv4_hc_mult;
    const int64_t n_groups      = hparams.dsv4_o_group_count;
    const int64_t n_heads_group = n_head / n_groups;
    const int64_t o_lora_rank   = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim   = n_heads_group*n_embd_head;
    const float   kq_scale      = 1.0f/sqrtf(float(n_embd_head));

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % n_groups == 0);

    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    // the whole block shares the mask row of its first query (the anchor)
    {
        ggml_tensor * m = inp_attn->self_kq_mask_swa_cnv;
        const int64_t n_blocks = ubatch.n_seqs_unq;
        const int64_t bd       = n_blocks > 0 ? n_tokens / n_blocks : 0;
        if (m && bd > 1 && n_tokens % n_blocks == 0 && m->ne[2] == 1 && m->ne[1] % bd == 0 && ggml_is_contiguous(m)) {
            ggml_tensor * m4 = ggml_reshape_4d(ctx0, m, m->ne[0], bd, m->ne[1]/bd, m->ne[3]);
            ggml_tensor * r0 = ggml_view_4d(ctx0, m4, m4->ne[0], 1, m4->ne[2], m4->ne[3], m4->nb[1], m4->nb[2], m4->nb[3], 0);
            m4 = ggml_repeat(ctx0, r0, m4);
            inp_attn->self_kq_mask_swa_cnv = ggml_reshape_4d(ctx0, m4, m->ne[0], m->ne[1], 1, m->ne[3]);
            cb(inp_attn->self_kq_mask_swa_cnv, "dspark_block_mask", -1);
        }
    }

    ggml_tensor * pre_prev = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        ggml_tensor * post = nullptr;
        ggml_tensor * comb = nullptr;

        ggml_tensor * attn_pre = build_hc_mixes(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, &post, &comb, il);

        ggml_tensor * cur;
        if (pre_prev == nullptr) {
            cur = ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, n_tokens, inpL->nb[2], 0));
        } else {
            cur = build_hc_pre(inpL, pre_prev, il);
        }
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
            qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            cb(qr, "qr_norm", il);

            ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
            q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, n_tokens);
            q = dflash_rope(ctx0, q, inp_pos, n_embd_head_rope, n_embd_head_nope, rope_type, freq_base);
            cb(q, "q", il);

            ggml_tensor * kv = build_lora_mm(layer.wkv, cur);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = dflash_rope(ctx0, kv, inp_pos, n_embd_head_rope, n_embd_head_nope, rope_type, freq_base);
            cb(kv, "kv", il);

            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr, nullptr,
                    q, kv, kv,
                    nullptr, layer.attn_sinks, nullptr,
                    kq_scale, il);
            cb(out, "attn_raw", il);

            out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, n_tokens);
            out = dflash_derope(ctx0, out, inp_pos, n_embd_head_rope, n_embd_head_nope, n_head, n_tokens, rope_type, freq_base);
            cb(out, "attn_derope", il);

            out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, n_tokens);
            out = ggml_permute(ctx0, out, 0, 2, 1, 3);
            ggml_tensor * oa = ggml_mul_mat(ctx0, ggml_reshape_3d(ctx0, layer.wo_a, layer.wo_a->ne[0], o_lora_rank, n_groups), out);
            cb(oa, "attn_wo_a", il);
            oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
            oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, n_tokens);

            cur = build_lora_mm(layer.wo_b, oa);
            cb(cur, "attn_out", il);
        }

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        ggml_tensor * ffn_pre = build_hc_mixes(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &post, &comb, il);

        cur = build_hc_pre(inpL, attn_pre, il);
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, post, comb, il);

        ggml_tensor * l_out = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
        cb(l_out, "l_out", il);
        ggml_build_forward_expand(gf, l_out);

        pre_prev = ffn_pre;
    }

    ggml_tensor * cur = build_hc_pre(inpL, pre_prev, -1);
    cb(cur, "hc_out", -1);

    // confidence head takes the un-normed collapsed state
    res->t_embd = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    ggml_tensor * output = model.output ? model.output : model.output_ext;
    if (output == nullptr) {
        throw std::runtime_error("dflash: the draft has no output projection; provide the target lm head");
    }

    cur = build_lora_mm(output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    build_dspark_markov_head(*this, model, inp_tokens);
}

// dense DSpark draft (Inkling 2 Mini)

static ggml_tensor * dflash_tok_embd(const llm_graph_context & g, const llama_model & model) {
    ggml_tensor * t = model.tok_embd ? model.tok_embd : model.tok_embd_ext;
    if (!t && g.cparams.ctx_other) {
        // local draft: the token embeddings of the target model next door
        t = llama_get_model(g.cparams.ctx_other)->tok_embd;
    }
    if (!t) {
        throw std::runtime_error("dflash: draft has no token embeddings; the target must provide them");
    }
    return t;
}

static ggml_tensor * dflash_lm_head(const llm_graph_context & g, const llama_model & model) {
    ggml_tensor * t = model.output ? model.output : model.output_ext;
    if (!t && g.cparams.ctx_other) {
        // local draft: the output projection of the target model next door
        t = llama_get_model(g.cparams.ctx_other)->output;
    }
    if (!t) {
        throw std::runtime_error("dflash: draft has no output projection; the target must provide it");
    }
    return t;
}

// DSpark block [anchor, mask_1, ..., mask_k] per sequence: slot k > 0 uses mask row k - 1,
// the anchor uses its (normed) token embedding
static ggml_tensor * dflash_inp_block(const llm_graph_context & g, const llama_model & model, ggml_tensor * inp_tokens) {
    const int64_t n_embd   = g.hparams.n_embd;
    const int64_t n_tokens = g.n_tokens;

    ggml_tensor * tok_embd = dflash_tok_embd(g, model);

    const int64_t n_blocks     = g.ubatch.n_seqs_unq;
    const int64_t block_drafts = n_blocks > 0 ? n_tokens / n_blocks : 0;

    if (!model.dspark_mask_embd || block_drafts == 0 || n_tokens % n_blocks != 0 ||
            block_drafts > (int64_t) g.hparams.dflash_block_size) {
        ggml_tensor * cur = ggml_get_rows(g.ctx0, tok_embd, inp_tokens);
        if (model.tok_norm && !model.dspark_mask_embd) {
            cur = g.build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
        }
        return cur;
    }

    ggml_tensor * anchors = ggml_view_2d(g.ctx0, inp_tokens, 1, n_blocks, (size_t) block_drafts * inp_tokens->nb[0], 0);
    anchors = ggml_get_rows(g.ctx0, tok_embd, ggml_cont_1d(g.ctx0, anchors, n_blocks));
    if (model.tok_norm) {
        anchors = g.build_norm(anchors, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    ggml_tensor * cur = ggml_reshape_3d(g.ctx0, anchors, n_embd, 1, n_blocks);
    if (block_drafts > 1) {
        ggml_tensor * masks = ggml_view_3d(g.ctx0, model.dspark_mask_embd, n_embd, block_drafts - 1, 1,
                model.dspark_mask_embd->nb[1], model.dspark_mask_embd->nb[2], 0);
        masks = ggml_repeat_4d(g.ctx0, ggml_cast(g.ctx0, masks, GGML_TYPE_F32), n_embd, block_drafts - 1, n_blocks, 1);
        cur = ggml_concat(g.ctx0, cur, masks, 1);
    }

    return ggml_reshape_2d(g.ctx0, cur, n_embd, n_tokens);
}

// DSpark Markov head on the block logits. With a context state (f_rnn) each block position also
// reads the decoder hidden state and the pooled target state; the chain is greedy (the draft
// server samples the argmax of each row).
static void dflash_build_markov_head(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * tokens,
        ggml_tensor * hidden,
        ggml_tensor * rnn_state) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = *g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    if (!w1 || !w2) {
        throw std::runtime_error("dflash: DSpark markov weights not loaded");
    }

    ggml_tensor * base = res.t_logits;
    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = base->ne[1];

    const int64_t n_blocks     = g.ubatch.n_seqs_unq;
    const int64_t block_drafts = n_blocks > 0 ? n_tok / n_blocks : 0;
    GGML_ASSERT(n_blocks > 0 && n_tok % n_blocks == 0 && "DSpark markov head requires equal-size blocks");
    if (block_drafts > (int64_t) g.hparams.dflash_block_size) {
        return;
    }

    const bool sample_from_anchor = static_cast<const llama_model_dflash &>(model).sample_from_anchor;
    const int64_t i_draft_beg     = sample_from_anchor ? 0 : 1;

    const size_t token_stride = (size_t) block_drafts * tokens->nb[0];
    const size_t base_stride  = (size_t) block_drafts * base->nb[1];

    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    const int64_t n_embd = g.hparams.n_embd;

    // n_rows values from offset off of the state at block position i, [n_rows, n_blocks]
    const auto state_rows = [&](int64_t n_rows, int64_t off, int64_t i) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, rnn_state, n_rows, n_blocks, (size_t) block_drafts * rnn_state->nb[1],
                i*rnn_state->nb[1] + off*ggml_element_size(rnn_state)));
    };

    ggml_tensor * f_rnn     = nullptr; // [n_embd, n_blocks]
    ggml_tensor * inv_temp  = nullptr; // [1, n_blocks]
    ggml_tensor * is_greedy = nullptr; // [1, n_blocks], 1 when inv_temp is 0
    if (rnn_state) {
        // anchor row: f_rnn; draft row i: [uniform, 1/temp, ...]
        GGML_ASSERT(rnn_state->ne[0] == n_embd);
        f_rnn = state_rows(n_embd, 0, 0);
        if (block_drafts > i_draft_beg) {
            inv_temp  = state_rows(1, 1, i_draft_beg);
            is_greedy = ggml_scale_bias(ctx0, ggml_step(ctx0, inv_temp), -1.0f, 1.0f);
        }
    }

    // the draws keep the top n_cand candidates, q of the verifier is their distribution
    const int64_t n_cand = std::min<int64_t>(64, n_vocab);
    GGML_ASSERT(!rnn_state || 2 + 2*n_cand <= n_embd);

    // draw the token of block position i from softmax(top_k(col) * inv_temp)
    // returns [n_embd, n_blocks] packed rows [token, n_cand, ids, probs] and sets the next prev
    const auto draw = [&](ggml_tensor * col, int64_t i, ggml_tensor *& next) {
        ggml_tensor * ids  = ggml_top_k(ctx0, col, n_cand); // [n_cand, n_blocks], unordered
        ggml_tensor * vals = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, col, 1, n_vocab, n_blocks), ids), n_cand, n_blocks);

        // the top-k order can change between runs, sort by logit so a seed draws the same tokens
        ggml_tensor * order = ggml_argsort(ctx0, vals, GGML_SORT_ORDER_DESC);
        ids  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids,  1, n_cand, n_blocks), order), n_cand, n_blocks);
        vals = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, vals, 1, n_cand, n_blocks), order), n_cand, n_blocks);

        ggml_tensor * probs = ggml_soft_max(ctx0, ggml_mul(ctx0, vals, inv_temp));

        // index of the first candidate whose cumulative probability passes the uniform
        ggml_tensor * n_over = ggml_sum_rows(ctx0, ggml_step(ctx0, ggml_sub(ctx0, ggml_cumsum(ctx0, probs), state_rows(1, 0, i))));
        ggml_tensor * idx    = ggml_cast(ctx0, ggml_scale_bias(ctx0, ggml_clamp(ctx0, n_over, 1.0f, (float) n_cand), -1.0f, (float) n_cand), GGML_TYPE_I32);

        ggml_tensor * ids_f  = ggml_cast(ctx0, ids, GGML_TYPE_F32);
        ggml_tensor * drawn  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids_f, 1, n_cand, n_blocks), idx), 1, n_blocks);
        ggml_tensor * argmax = ggml_reshape_2d(ctx0, ggml_cast(ctx0, ggml_argmax(ctx0, col), GGML_TYPE_F32), 1, n_blocks);

        // greedy keeps the exact argmax
        ggml_tensor * tok = ggml_add(ctx0, drawn, ggml_mul(ctx0, is_greedy, ggml_sub(ctx0, argmax, drawn)));
        next = ggml_cast(ctx0, ggml_reshape_1d(ctx0, tok, n_blocks), GGML_TYPE_I32);

        ggml_tensor * k_col = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_blocks), (float) n_cand);
        ggml_tensor * row   = ggml_concat(ctx0, ggml_concat(ctx0, ggml_concat(ctx0, tok, k_col, 0), ids_f, 0), probs, 0);
        return ggml_pad(ctx0, row, n_embd - row->ne[0], 0, 0, 0);
    };

    const float softcap = g.hparams.f_final_logit_softcapping;

    ggml_tensor * cat      = nullptr;
    ggml_tensor * cat_draw = nullptr;

    if (!sample_from_anchor) {
        // bonus anchor slot: logits pass through unbiased, the draw row is unread
        cat = ggml_cont(ctx0, ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, 0));
        if (rnn_state) {
            cat_draw = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_blocks), 0.0f);
        }
    }

    ggml_tensor * state = nullptr; // [rank, n_blocks]

    for (int64_t i = i_draft_beg; i < block_drafts; ++i) {
        ggml_tensor * w1_prev = ggml_get_rows(ctx0, w1, prev); // [rank, n_blocks]
        ggml_tensor * markov  = w1_prev;

        if (rnn_state) {
            const int64_t rank = w1_prev->ne[0];
            if (state == nullptr) {
                state = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, n_blocks), 0.0f);
            }

            ggml_tensor * hidden_i = ggml_view_2d(ctx0, hidden, hidden->ne[0], n_blocks,
                    (size_t) block_drafts * hidden->nb[1], i*hidden->nb[1]);
            ggml_tensor * joint = ggml_concat(ctx0, ggml_concat(ctx0, state, w1_prev, 0), ggml_cont(ctx0, hidden_i), 0);
            if (f_rnn) {
                joint = ggml_concat(ctx0, joint, f_rnn, 0);
            }
            joint = g.build_lora_mm(model.dspark_joint_proj, joint);
            if (model.dspark_joint_proj_b) {
                joint = ggml_add(ctx0, joint, model.dspark_joint_proj_b);
            }

            const auto chunk = [&](int64_t k) {
                return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, n_blocks, joint->nb[1], k*rank*ggml_element_size(joint)));
            };
            ggml_tensor * gate = ggml_sigmoid(ctx0, chunk(0));
            ggml_tensor * cand = ggml_tanh(ctx0, chunk(1));

            // state = gate * state + (1 - gate) * cand
            state  = ggml_add(ctx0, cand, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, cand)));
            markov = ggml_tanh(ctx0, chunk(2));
        }

        ggml_tensor * bias = g.build_lora_mm(w2, markov);
        if (model.dspark_markov_w2_b) {
            bias = ggml_add(ctx0, bias, model.dspark_markov_w2_b);
        }

        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, i*base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);
        if (softcap > 0.0f) {
            col = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, col, 1.0f/softcap)), softcap);
        }

        cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;

        if (rnn_state) {
            ggml_tensor * packed = draw(col, i, prev);
            cat_draw = cat_draw ? ggml_concat(ctx0, cat_draw, packed, 1) : packed;
        } else if (i + 1 < block_drafts) {
            prev = ggml_argmax(ctx0, col);
        }
    }

    if (cat_draw) {
        // position-major like cat; restore the ubatch block-major order
        ggml_tensor * draws = ggml_reshape_3d(ctx0, cat_draw, n_embd, n_blocks, block_drafts);
        draws = ggml_cont(ctx0, ggml_permute(ctx0, draws, 0, 2, 1, 3));
        res.t_h_nextn = ggml_reshape_2d(ctx0, draws, n_embd, n_tok);
        ggml_build_forward_expand(g.gf, res.t_h_nextn);
    }

    // cat is position-major; restore the block-major ubatch order
    ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3));
    out = ggml_reshape_2d(ctx0, out, n_vocab, n_tok);

    res.t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

llama_model_dflash::graph_dense::graph_dense(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params), model(model) {
    inp_pos  = build_inp_pos();
    inp_attn = build_attn_inp_kv_iswa();

    if (!ubatch.token) {
        build_inject_ctx_mix();
        return;
    }

    // the target uploads tok_embd/output after the context exists; reserve a minimal graph until then
    if (ubatch.token && model.tok_embd == nullptr && model.tok_embd_ext == nullptr && cparams.ctx_other == nullptr) {
        ggml_tensor * cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
        ggml_set_input(cur);
        cur = ggml_scale(ctx0, cur, 1.0f);
        ggml_set_output(cur);

        res->t_embd = cur;

        ggml_build_forward_expand(gf, cur);
        return;
    }

    ggml_tensor * rnn_state = nullptr;

    if (ubatch.embd) {
        // block tokens arrive with mixed token/state batches, the state is f_rnn on the anchor row
        auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd);
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        inp->h      = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
        ggml_set_name(inp->tokens, "draft_tokens");
        ggml_set_name(inp->h, "draft_state");
        ggml_set_input(inp->tokens);
        ggml_set_input(inp->h);

        inp_tokens    = inp->tokens;
        rnn_state     = inp->h;
        res->t_inp_tokens = inp_tokens;

        res->add_input(std::move(inp));
    } else {
        auto inp = std::make_unique<llm_graph_input_embd>(hparams.n_embd);
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);
        ggml_set_name(inp->tokens, "draft_tokens");

        inp_tokens    = inp->tokens;
        res->t_inp_tokens = inp_tokens;

        res->add_input(std::move(inp));
    }

    ggml_tensor * cur = dflash_inp_block(*this, model, inp_tokens);
    cb(cur, "inp_noise_embd", -1);

    for (int il = 0; il < n_layer; ++il) {
        cur = build_layer(cur, il);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    ggml_tensor * logits = build_lora_mm(dflash_lm_head(*this, model), cur);
    if (logits->ne[0] > (int64_t) model.vocab.n_tokens()) {
        logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, model.vocab.n_tokens(), logits->ne[1], logits->nb[1], 0));
    }
    if (model.dflash_selector_hidden) {
        if (hparams.f_logit_scale != 0.0f) {
            logits = ggml_scale(ctx0, logits, hparams.f_logit_scale);
        }
        const float cap = hparams.f_final_logit_softcapping;
        if (cap > 0.0f && !hparams.dflash_softcap_post) {
            logits = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, logits, 1.0f / cap)), cap);
        }
    }
    cb(logits, "result_output", -1);
    res->t_logits = logits;
    ggml_build_forward_expand(gf, logits);

    if (model.dflash_selector_hidden) {
        build_dflash2_selector(*this, model, inp_tokens);
    } else if (!hparams.dspark_f_rnn) {
        dflash_build_markov_head(*this, model, inp_tokens, nullptr, nullptr);
    } else if (rnn_state) {
        dflash_build_markov_head(*this, model, inp_tokens, cur, rnn_state);
    }
    // graphs built without the state rows (reserve, warmup) skip the markov head
}

ggml_tensor * llama_model_dflash::graph_dense::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) {
    return ggml_rope_ext(ctx0, cur, pos, nullptr, n_rot, rope_type, 0, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
}

// DFlash2 shares the FC projection across layers. DSpark mixes the target features per layer.
ggml_tensor * llama_model_dflash::graph_dense::build_inject_ctx_mix() {
    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    const int64_t n_target   = n_embd_inp / hparams.n_embd;

    ggml_tensor * feats;
    if (layer_inp_src) {
        GGML_ASSERT(layer_inp_src->ne[0] == n_embd_inp);
        auto inp = std::make_unique<llm_graph_input_batch_idxs>();
        inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->idxs);
        feats = ggml_get_rows(ctx0, layer_inp_src, inp->idxs);
        res->add_input(std::move(inp));
    } else {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);
        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, n_tokens);
        ggml_set_input(inp->embd);
        feats = inp->embd;
        res->add_input(std::move(inp));
    }

    ggml_tensor * projected = nullptr;
    if (model.dflash_selector_hidden) {
        projected = build_lora_mm(model.fc, feats, model.fc_s);
        projected = build_norm(projected, model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
    } else {
        feats = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, feats, hparams.n_embd, n_target, n_tokens), 1, 0, 2, 3));
    }
    cb(feats, "inp_target_features", -1);

    const auto build_mix = [&](ggml_tensor * mix, ggml_tensor * norm, int il) {
        ggml_tensor * cur = ggml_reshape_2d(ctx0, build_lora_mm(mix, feats), hparams.n_embd, n_tokens);
        return build_norm(cur, norm, nullptr, LLM_NORM_RMS, il);
    };

    // the driver keeps the f_rnn rows of the context positions
    if (model.dspark_markov_ctx_mix) {
        res->t_h_nextn = build_mix(model.dspark_markov_ctx_mix, model.dspark_markov_ctx_norm, -1);
        cb(res->t_h_nextn, "f_rnn", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
    }

    const int64_t n_head_kv   = hparams.n_head_kv();
    const int64_t n_embd_head = hparams.n_embd_head_k();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur = projected ? projected : build_mix(layer.dflash_ctx_mix, layer.dflash_ctx_norm, il);
        ggml_tensor * k = projected ? build_lora_mm(layer.wk, cur, layer.wk_s) : build_lora_mm(layer.dflash_wk_ctx, cur);
        ggml_tensor * v = projected ? build_lora_mm(layer.wv, cur, layer.wv_s) : build_lora_mm(layer.dflash_wv_ctx, cur);

        ggml_tensor * Kcur = ggml_reshape_3d(ctx0, k, n_embd_head, n_head_kv, n_tokens);
        ggml_tensor * Vcur = ggml_reshape_3d(ctx0, v, n_embd_head, n_head_kv, n_tokens);

        Kcur = build_norm(Kcur, projected ? layer.attn_k_norm : layer.dflash_attn_k_ctx_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = build_rope(Kcur, inp_pos, il);
        cb(Kcur, "Kcur_injected", il);
        cb(Vcur, "Vcur_injected", il);

        const bool is_swa = hparams.is_swa(il);
        const auto * kv   = is_swa ? inp_attn->mctx->get_swa() : inp_attn->mctx->get_base();
        ggml_tensor * k_idxs = is_swa ? inp_attn->get_k_idxs_swa() : inp_attn->get_k_idxs();
        ggml_tensor * v_idxs = is_swa ? inp_attn->get_v_idxs_swa() : inp_attn->get_v_idxs();
        ggml_tensor * k_rot  = is_swa ? inp_attn->self_k_rot_swa : inp_attn->self_k_rot;
        ggml_tensor * v_rot  = is_swa ? inp_attn->self_v_rot_swa : inp_attn->self_v_rot;
        if (k_rot) {
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
        }
        if (v_rot) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
        }
        ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur, k_idxs, il));
        ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur, v_idxs, il));
    }

    return nullptr;
}

ggml_tensor * llama_model_dflash::graph_dense::build_layer(ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    const int64_t n_head      = hparams.n_head(il);
    const int64_t n_head_kv   = hparams.n_head_kv(il);
    const int64_t n_embd_head = hparams.n_embd_head_k();
    const float   kq_scale    = hparams.f_attention_scale != 0.0f ? hparams.f_attention_scale : 1.0f/sqrtf(float(n_embd_head));

    ggml_tensor * inpL = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "attn_norm", il);

    ggml_tensor * attn_dynamic = nullptr;
    if (layer.dflash_attn_conv_proj) {
        attn_dynamic = build_lora_mm(layer.dflash_attn_conv_proj, cur);
        cur = build_dflash2_conv(*this, cur, attn_dynamic, layer.dflash_attn_conv_base, 0);
    }

    auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);
    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    cur = build_attn(inp_attn,
            layer.wo, nullptr, layer.wo_s,
            Qcur, Kcur, Vcur,
            nullptr, nullptr, nullptr,
            kq_scale, il);
    cb(cur, "attn_out", il);

    if (attn_dynamic) {
        cur = build_dflash2_conv(*this, cur, attn_dynamic, layer.dflash_attn_conv_base, 1);
    }

    ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
    cb(ffn_inp, "ffn_inp", il);

    cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * ffn_dynamic = nullptr;
    if (layer.dflash_ffn_conv_proj) {
        ffn_dynamic = build_lora_mm(layer.dflash_ffn_conv_proj, cur);
        cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 0);
    }
    cur = build_ffn(cur,
            layer.ffn_up,   nullptr, layer.ffn_up_s,
            layer.ffn_gate, nullptr, layer.ffn_gate_s,
            layer.ffn_down, nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    if (ffn_dynamic) {
        cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 1);
    }

    cur = ggml_add(ctx0, cur, ffn_inp);
    cb(cur, "l_out", il);

    return cur;
}

std::unique_ptr<llm_graph_context> llama_model_dflash::build_arch_graph(const llm_graph_params & params) const {
    switch (params.gtype) {
        case LLM_GRAPH_TYPE_DEFAULT:
        case LLM_GRAPH_TYPE_DECODER:
            if (backbone == BACKBONE_DENSE) {
                return std::make_unique<graph_dense>(*this, params);
            }
            return std::make_unique<graph_dsv41>(*this, params);
        default:
            throw std::runtime_error("dflash: unsupported graph type");
    }
}
