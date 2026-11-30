import os
import sys
import time
import math
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# 0. 双路 CPU 物理核心自动检测与配置
# ==============================================================================
t0 = time.time()
print("=" * 80, flush=True)
print("🚀 UPWARD ISOMETRIC EMBEDDING VERIFICATION (Qwen2.5-0.5B -> Qwen2.5-7B)", flush=True)
print("=" * 80, flush=True)

num_threads = os.cpu_count() or 16
torch.set_num_threads(num_threads)
print(f"⚙️  [Step 0/6] Configured PyTorch CPU threads: {torch.get_num_threads()}", flush=True)

SMALL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE_ID = "Qwen/Qwen2.5-7B-Instruct"
DTYPE = torch.float32

# ==============================================================================
# 1. 加载小模型 (0.5B) 并构建“零预训练权重”的空白 7B 架构
# ==============================================================================
print(f"\n⏳ [Step 1/6] Loading trained Small Model ({SMALL_ID}) in float32...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(SMALL_ID)
m_small = AutoModelForCausalLM.from_pretrained(SMALL_ID, dtype=DTYPE)
m_small.eval()
print(f"   ✅ Small Model loaded in {time.time() - t0:.2f}s.", flush=True)

print(f"\n⏳ [Step 2/6] Building EMPTY Large Model skeleton ({LARGE_ID} config only, NO 7B weights)...", flush=True)
t_step = time.time()
cfg_large = AutoConfig.from_pretrained(LARGE_ID)
cfg_large.vocab_size = m_small.config.vocab_size
cfg_large.tie_word_embeddings = False
# 关键引理：Epsilon Scaling Law (eps_large = (d_small / d_large) * eps_small)
cfg_large.rms_norm_eps = m_small.config.rms_norm_eps * (m_small.config.hidden_size / cfg_large.hidden_size)

torch.manual_seed(42)
m_large = AutoModelForCausalLM.from_config(cfg_large).to(dtype=DTYPE)
m_large.generation_config = m_small.generation_config
m_large.eval()

test_prompt = "Explain why photosynthesis is the foundation of most food webs on Earth."
inputs = tokenizer(test_prompt, return_tensors="pt")
with torch.no_grad():
    logits_small = m_small(**inputs).logits
    logits_large_before = m_large(**inputs).logits
    err_before = (logits_large_before - logits_small).abs().max().item()
print(f"   ✅ Empty 7B skeleton created in {time.time() - t_step:.2f}s (rms_norm_eps = {cfg_large.rms_norm_eps:.2e}).", flush=True)
print(f"   📊 Baseline Max |Logits_Large - Logits_Small| BEFORE mapping: {err_before:.6f}", flush=True)

# ==============================================================================
# 2. 提取尺寸参数与构造全局等距嵌入算子 P (3584 x 896) 及其正交补 P_perp
# ==============================================================================
print("\n⏳ [Step 3/6] Constructing Global Isometric Embedding P (3584 x 896) & Orthogonal Complement P_perp...", flush=True)
t_step = time.time()

L_small = m_small.config.num_hidden_layers       # 24
d_small = m_small.config.hidden_size             # 896
m_small_mlp = m_small.config.intermediate_size   # 4864
H_small = m_small.config.num_attention_heads     # 14
H_kv_small = m_small.config.num_key_value_heads  # 2
dh_small = d_small // H_small                    # 64
G_small = H_small // H_kv_small                  # 7

L_large = m_large.config.num_hidden_layers       # 28
d_large = m_large.config.hidden_size             # 3584
m_large_mlp = m_large.config.intermediate_size   # 18944
H_large = m_large.config.num_attention_heads     # 28
H_kv_large = m_large.config.num_key_value_heads  # 4
dh_large = d_large // H_large                    # 128
G_large = H_large // H_kv_large                  # 7

torch.manual_seed(2026)
rand_mat = torch.randn(d_large, d_large, dtype=DTYPE)
P_full, _ = torch.linalg.qr(rand_mat, mode="complete")
P = P_full[:, :d_small].contiguous()
P_perp = P_full[:, d_small:].contiguous()

s_vals = torch.linalg.svdvals(P)
kappa_P = (s_vals.max() / s_vals.min()).item()
ortho_err = torch.norm(P.t() @ P - torch.eye(d_small)).item()
print(f"   ✅ Operator P verified in {time.time() - t_step:.2f}s | kappa_2(P) = {kappa_P:.6f} | ||P^T P - I||_F = {ortho_err:.2e}", flush=True)

# ==============================================================================
# 3. 词表边界与末层 RMSNorm 精确等距映射
# ==============================================================================
print("\n⏳ [Step 4/6] Mapping Vocabulary Embeddings, LM Head, and Final Readout RMSNorm...", flush=True)
t_step = time.time()

with torch.no_grad():
    E_small = m_small.model.embed_tokens.weight.detach()
    m_large.model.embed_tokens.weight.copy_(E_small @ P.t())

    gamma_final_small = m_small.model.norm.weight.detach()
    W_lm_small_folded = m_small.lm_head.weight.detach() * gamma_final_small.unsqueeze(0)
    m_large.lm_head.weight.copy_(W_lm_small_folded @ P.t())

    norm_scale = math.sqrt(d_small / d_large)
    m_large.model.norm.weight.fill_(norm_scale)

Q_head = torch.zeros(dh_large, dh_small, dtype=DTYPE)
for i in range(dh_small // 2):
    Q_head[2 * i, i] = 1.0
    Q_head[dh_large // 2 + 2 * i, dh_small // 2 + i] = 1.0

print(f"   ✅ Vocabulary & RoPE Head Operator mapped in {time.time() - t_step:.2f}s (norm_scale = {norm_scale:.4f}).", flush=True)

# ==============================================================================
# 4. 逐层映射：前 24 层精确等距嵌入 + 第 25~28 层恒等残差嵌入
# ==============================================================================
print(f"\n⏳ [Step 5/6] Mapping {L_small} Active Layers + {L_large - L_small} Identity-Residual Layers...", flush=True)
t_step = time.time()
attn_temp_scale = math.sqrt(dh_large / dh_small)

with torch.no_grad():
    for l_idx in range(L_large):
        t_layer_start = time.time()
        l_large = m_large.model.layers[l_idx]

        if l_idx < L_small:
            l_small = m_small.model.layers[l_idx]

            gamma_in = l_small.input_layernorm.weight.detach()
            l_large.input_layernorm.weight.fill_(norm_scale)

            W_Q_s = l_small.self_attn.q_proj.weight.detach() * gamma_in.unsqueeze(0)
            b_Q_s = l_small.self_attn.q_proj.bias.detach()
            W_K_s = l_small.self_attn.k_proj.weight.detach() * gamma_in.unsqueeze(0)
            b_K_s = l_small.self_attn.k_proj.bias.detach()
            W_V_s = l_small.self_attn.v_proj.weight.detach() * gamma_in.unsqueeze(0)
            b_V_s = l_small.self_attn.v_proj.bias.detach()
            W_O_s = l_small.self_attn.o_proj.weight.detach()

            W_Q_l = torch.zeros(H_large * dh_large, d_large, dtype=DTYPE)
            b_Q_l = torch.zeros(H_large * dh_large, dtype=DTYPE)
            W_K_l = torch.zeros(H_kv_large * dh_large, d_large, dtype=DTYPE)
            b_K_l = torch.zeros(H_kv_large * dh_large, dtype=DTYPE)
            W_V_l = torch.zeros(H_kv_large * dh_large, d_large, dtype=DTYPE)
            b_V_l = torch.zeros(H_kv_large * dh_large, dtype=DTYPE)
            W_O_l = torch.zeros(d_large, H_large * dh_large, dtype=DTYPE)

            for g in range(H_kv_small):
                k_block = W_K_s[g * dh_small : (g + 1) * dh_small, :]
                bk_block = b_K_s[g * dh_small : (g + 1) * dh_small]
                W_K_l[g * dh_large : (g + 1) * dh_large, :] = Q_head @ k_block @ P.t()
                b_K_l[g * dh_large : (g + 1) * dh_large] = Q_head @ bk_block

                v_block = W_V_s[g * dh_small : (g + 1) * dh_small, :]
                bv_block = b_V_s[g * dh_small : (g + 1) * dh_small]
                W_V_l[g * dh_large : (g + 1) * dh_large, :] = Q_head @ v_block @ P.t()
                b_V_l[g * dh_large : (g + 1) * dh_large] = Q_head @ bv_block

                for r in range(G_small):
                    h_s = g * G_small + r
                    h_l = g * G_large + r
                    q_block = W_Q_s[h_s * dh_small : (h_s + 1) * dh_small, :]
                    bq_block = b_Q_s[h_s * dh_small : (h_s + 1) * dh_small]
                    W_Q_l[h_l * dh_large : (h_l + 1) * dh_large, :] = attn_temp_scale * (Q_head @ q_block @ P.t())
                    b_Q_l[h_l * dh_large : (h_l + 1) * dh_large] = attn_temp_scale * (Q_head @ bq_block)

                    o_block = W_O_s[:, h_s * dh_small : (h_s + 1) * dh_small]
                    W_O_l[:, h_l * dh_large : (h_l + 1) * dh_large] = P @ o_block @ Q_head.t()

            for g in range(H_kv_small, H_kv_large):
                W_K_l[g * dh_large : (g + 1) * dh_large, :] = 0.02 * torch.randn(dh_large, d_large - d_small) @ P_perp.t()
                W_V_l[g * dh_large : (g + 1) * dh_large, :] = 0.02 * torch.randn(dh_large, d_large - d_small) @ P_perp.t()
                for r in range(G_large):
                    h_l = g * G_large + r
                    W_Q_l[h_l * dh_large : (h_l + 1) * dh_large, :] = 0.02 * torch.randn(dh_large, d_large - d_small) @ P_perp.t()

            l_large.self_attn.q_proj.weight.copy_(W_Q_l)
            l_large.self_attn.q_proj.bias.copy_(b_Q_l)
            l_large.self_attn.k_proj.weight.copy_(W_K_l)
            l_large.self_attn.k_proj.bias.copy_(b_K_l)
            l_large.self_attn.v_proj.weight.copy_(W_V_l)
            l_large.self_attn.v_proj.bias.copy_(b_V_l)
            l_large.self_attn.o_proj.weight.copy_(W_O_l)

            gamma_post = l_small.post_attention_layernorm.weight.detach()
            l_large.post_attention_layernorm.weight.fill_(norm_scale)

            W_gate_s = l_small.mlp.gate_proj.weight.detach() * gamma_post.unsqueeze(0)
            W_up_s = l_small.mlp.up_proj.weight.detach() * gamma_post.unsqueeze(0)
            W_down_s = l_small.mlp.down_proj.weight.detach()

            m_new = m_large_mlp - m_small_mlp
            omega_gate = 0.02 * torch.randn(m_new, d_large - d_small, dtype=DTYPE)
            omega_up = 0.02 * torch.randn(m_new, d_large - d_small, dtype=DTYPE)

            
            W_gate_l = torch.cat([W_gate_s @ P.t(), omega_gate @ P_perp.t()], dim=0)
            W_up_l = torch.cat([W_up_s @ P.t(), omega_up @ P_perp.t()], dim=0)
            W_down_l = torch.cat([P @ W_down_s, torch.zeros(d_large, m_new, dtype=DTYPE)], dim=1)

            l_large.mlp.gate_proj.weight.copy_(W_gate_l)
            l_large.mlp.up_proj.weight.copy_(W_up_l)
            l_large.mlp.down_proj.weight.copy_(W_down_l)

            layer_type = "Isometric Active Layer"
        else:
            l_large.input_layernorm.weight.fill_(norm_scale)
            l_large.post_attention_layernorm.weight.fill_(norm_scale)
            l_large.self_attn.q_proj.bias.zero_()
            l_large.self_attn.k_proj.bias.zero_()
            l_large.self_attn.v_proj.bias.zero_()
            l_large.self_attn.o_proj.weight.zero_()
            l_large.mlp.down_proj.weight.zero_()
            layer_type = "Identity Residual Layer"

        print(f"   ↳ Layer [{l_idx + 1:02d}/{L_large}] ({layer_type}) mapped in {time.time() - t_layer_start:.2f}s", flush=True)

print(f"   ✅ All {L_large} layers mapped in {time.time() - t_step:.2f}s!", flush=True)

# ==============================================================================
# 5. Step = 0 严格保真度校验 (Logits 最大绝对误差 & 逐字文本生成一致性)
# ==============================================================================
print("\n⏳ [Step 6/6] Running Step = 0 Exact Function-Preserving Verification...", flush=True)
with torch.no_grad():
    logits_large_after = m_large(**inputs).logits
    max_abs_err = (logits_large_after - logits_small).abs().max().item()
    mean_abs_err = (logits_large_after - logits_small).abs().mean().item()

    top1_small = logits_small.argmax(dim=-1)
    top1_large = logits_large_after.argmax(dim=-1)
    token_match_rate = (top1_small == top1_large).float().mean().item() * 100.0

    gen_small = m_small.generate(
        **inputs, max_new_tokens=20, do_sample=False, temperature=None, top_p=None, top_k=None
    )
    gen_large = m_large.generate(
        **inputs, max_new_tokens=20, do_sample=False, temperature=None, top_p=None, top_k=None
    )
    text_small = tokenizer.decode(gen_small[0, inputs.input_ids.size(1):], skip_special_tokens=True)
    text_large = tokenizer.decode(gen_large[0, inputs.input_ids.size(1):], skip_special_tokens=True)

print("\n" + "=" * 80, flush=True)
print("🎉 VERIFICATION RESULTS AT TRAINING STEP = 0", flush=True)
print("=" * 80, flush=True)
print(f"   • Max  |Logits_Large - Logits_Small| BEFORE mapping : {err_before:.6f}", flush=True)
print(f"   • Max  |Logits_Large - Logits_Small| AFTER  mapping : {max_abs_err:.6f}", flush=True)
print(f"   • Mean |Logits_Large - Logits_Small| AFTER  mapping : {mean_abs_err:.6f}", flush=True)
print(f"   • Token-by-Token Argmax Agreement                   : {token_match_rate:.2f}%", flush=True)
print(f"   • Exact Text Match (20 Generated Tokens)            : {text_small == text_large}", flush=True)
print(f"   • Small Model (0.5B) Greedy Output : '{text_small.strip()}'", flush=True)
print(f"   • Large Model (7.0B) Greedy Output : '{text_large.strip()}'", flush=True)
print(f"   • Total Elapsed Wall-Clock Time    : {time.time() - t0:.2f}s", flush=True)
print("=" * 80, flush=True)













