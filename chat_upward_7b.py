import os
import sys
import time
import math
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# 0. 双路 CPU 核心绑定与初始化
# ==============================================================================
t0 = time.time()
num_threads = os.cpu_count() or 16
torch.set_num_threads(num_threads)

SMALL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE_ID = "Qwen/Qwen2.5-7B-Instruct"
CALC_DTYPE = torch.float32
CHAT_DTYPE = torch.bfloat16 if torch.cpu.is_bf16_supported() else torch.float32

print("=" * 80, flush=True)
print("🔮 MATHEMATICAL UPWARD EXPANSION: 0.5B -> 7.6B LIVE CHAT DEMO (STEP = 0)", flush=True)
print(f"⚙️  Using {torch.get_num_threads()} CPU threads | Chat precision: {CHAT_DTYPE}", flush=True)
print("=" * 80, flush=True)

# ==============================================================================
# 1. 加载 0.5B 小模型 & 创建零权重的 7.6B 大模型架构
# ==============================================================================
print("\n⏳ [1/4] Loading Small Model (Qwen2.5-0.5B-Instruct)...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(SMALL_ID)
m_small = AutoModelForCausalLM.from_pretrained(SMALL_ID, dtype=CALC_DTYPE).eval()

print("⏳ [2/4] Initializing EMPTY 7.6B Large Model skeleton (0% 7B weights)...", flush=True)
cfg_large = AutoConfig.from_pretrained(LARGE_ID)
cfg_large.vocab_size = m_small.config.vocab_size
cfg_large.tie_word_embeddings = False
# Epsilon Scaling Law: eps_large = (d_small / d_large) * eps_small
cfg_large.rms_norm_eps = m_small.config.rms_norm_eps * (m_small.config.hidden_size / cfg_large.hidden_size)

torch.manual_seed(42)
m_large = AutoModelForCausalLM.from_config(cfg_large).to(dtype=CALC_DTYPE).eval()
m_large.generation_config = m_small.generation_config

# ==============================================================================
# 2. 执行闭式正交等距嵌入 (Upward Isometric Embedding)
# ==============================================================================
print("⏳ [3/4] Synthesizing all 7.6B parameters mathematically from 0.5B...", flush=True)
L_small, d_small, m_small_mlp = m_small.config.num_hidden_layers, m_small.config.hidden_size, m_small.config.intermediate_size
H_small, H_kv_small = m_small.config.num_attention_heads, m_small.config.num_key_value_heads
dh_small, G_small = d_small // H_small, H_small // H_kv_small

L_large, d_large, m_large_mlp = m_large.config.num_hidden_layers, m_large.config.hidden_size, m_large.config.intermediate_size
H_large, H_kv_large = m_large.config.num_attention_heads, m_large.config.num_key_value_heads
dh_large, G_large = d_large // H_large, H_large // H_kv_large

torch.manual_seed(2026)
P_full, _ = torch.linalg.qr(torch.randn(d_large, d_large, dtype=CALC_DTYPE), mode="complete")
P = P_full[:, :d_small].contiguous()
P_perp = P_full[:, d_small:].contiguous()

Q_head = torch.zeros(dh_large, dh_small, dtype=CALC_DTYPE)
for i in range(dh_small // 2):
    Q_head[2 * i, i] = 1.0
    Q_head[dh_large // 2 + 2 * i, dh_small // 2 + i] = 1.0

norm_scale = math.sqrt(d_small / d_large)
attn_temp_scale = math.sqrt(dh_large / dh_small)

with torch.no_grad():
    m_large.model.embed_tokens.weight.copy_(m_small.model.embed_tokens.weight.detach() @ P.t())
    gamma_final = m_small.model.norm.weight.detach()
    m_large.lm_head.weight.copy_((m_small.lm_head.weight.detach() * gamma_final.unsqueeze(0)) @ P.t())
    m_large.model.norm.weight.fill_(norm_scale)

    for l_idx in range(L_large):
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

            W_Q_l = torch.zeros(H_large * dh_large, d_large, dtype=CALC_DTYPE)
            b_Q_l = torch.zeros(H_large * dh_large, dtype=CALC_DTYPE)
            W_K_l = torch.zeros(H_kv_large * dh_large, d_large, dtype=CALC_DTYPE)
            b_K_l = torch.zeros(H_kv_large * dh_large, dtype=CALC_DTYPE)
            W_V_l = torch.zeros(H_kv_large * dh_large, d_large, dtype=CALC_DTYPE)
            b_V_l = torch.zeros(H_kv_large * dh_large, dtype=CALC_DTYPE)
            W_O_l = torch.zeros(d_large, H_large * dh_large, dtype=CALC_DTYPE)

            for g in range(H_kv_small):
                W_K_l[g * dh_large : (g + 1) * dh_large, :] = Q_head @ W_K_s[g * dh_small : (g + 1) * dh_small, :] @ P.t()
                b_K_l[g * dh_large : (g + 1) * dh_large] = Q_head @ b_K_s[g * dh_small : (g + 1) * dh_small]
                W_V_l[g * dh_large : (g + 1) * dh_large, :] = Q_head @ W_V_s[g * dh_small : (g + 1) * dh_small, :] @ P.t()
                b_V_l[g * dh_large : (g + 1) * dh_large] = Q_head @ b_V_s[g * dh_small : (g + 1) * dh_small]
                for r in range(G_small):
                    h_s, h_l = g * G_small + r, g * G_large + r
                    W_Q_l[h_l * dh_large : (h_l + 1) * dh_large, :] = attn_temp_scale * (Q_head @ W_Q_s[h_s * dh_small : (h_s + 1) * dh_small, :] @ P.t())
                    b_Q_l[h_l * dh_large : (h_l + 1) * dh_large] = attn_temp_scale * (Q_head @ b_Q_s[h_s * dh_small : (h_s + 1) * dh_small])
                    W_O_l[:, h_l * dh_large : (h_l + 1) * dh_large] = P @ W_O_s[:, h_s * dh_small : (h_s + 1) * dh_small] @ Q_head.t()

            for g in range(H_kv_small, H_kv_large):
                W_K_l[g * dh_large : (g + 1) * dh_large, :] = 0.02 * torch.randn(dh_large, d_large - d_small) @ P_perp.t()
                W_V_l[g * dh_large : (g + 1) * dh_large, :] = 0.02 * torch.randn(dh_large, d_large - d_small) @ P_perp.t()
                for r in range(G_large):
                    h_l = g * G_large + r
                    W_Q_l[h_l * dh_large : (h_l + 1) * dh_large, :] = 0.02 * torch.randn(dh_large, d_large - d_small) @ P_perp.t()

            l_large.self_attn.q_proj.weight.copy_(W_Q_l); l_large.self_attn.q_proj.bias.copy_(b_Q_l)
            l_large.self_attn.k_proj.weight.copy_(W_K_l); l_large.self_attn.k_proj.bias.copy_(b_K_l)
            l_large.self_attn.v_proj.weight.copy_(W_V_l); l_large.self_attn.v_proj.bias.copy_(b_V_l)
            l_large.self_attn.o_proj.weight.copy_(W_O_l)

            gamma_post = l_small.post_attention_layernorm.weight.detach()
            l_large.post_attention_layernorm.weight.fill_(norm_scale)
            W_gate_s = l_small.mlp.gate_proj.weight.detach() * gamma_post.unsqueeze(0)
            W_up_s = l_small.mlp.up_proj.weight.detach() * gamma_post.unsqueeze(0)
            W_down_s = l_small.mlp.down_proj.weight.detach()

            m_new = m_large_mlp - m_small_mlp
            W_gate_l = torch.cat([W_gate_s @ P.t(), (0.02 * torch.randn(m_new, d_large - d_small)) @ P_perp.t()], dim=0)
            W_up_l = torch.cat([W_up_s @ P.t(), (0.02 * torch.randn(m_new, d_large - d_small)) @ P_perp.t()], dim=0)
            W_down_l = torch.cat([P @ W_down_s, torch.zeros(d_large, m_new, dtype=CALC_DTYPE)], dim=1)
            l_large.mlp.gate_proj.weight.copy_(W_gate_l)
            l_large.mlp.up_proj.weight.copy_(W_up_l)
            l_large.mlp.down_proj.weight.copy_(W_down_l)
        else:
            l_large.input_layernorm.weight.fill_(norm_scale)
            l_large.post_attention_layernorm.weight.fill_(norm_scale)
            l_large.self_attn.q_proj.bias.zero_()
            l_large.self_attn.k_proj.bias.zero_()
            l_large.self_attn.v_proj.bias.zero_()
            l_large.self_attn.o_proj.weight.zero_()
            l_large.mlp.down_proj.weight.zero_()

        if (l_idx + 1) % 7 == 0:
            print(f"   ↳ Progress: {l_idx + 1}/{L_large} layers synthesized...", flush=True)

# 释放小模型并将 7.6B 转为 bfloat16 加速双路 CPU 推理
del m_small
print(f"⏳ [4/4] Converting 7.6B model to {CHAT_DTYPE} for fast CPU chat...", flush=True)
m_large = m_large.to(dtype=CHAT_DTYPE).eval()

print("\n" + "=" * 80)
print(f"🎉 7.6B STEP-0 MATHEMATICAL MODEL READY IN {time.time() - t0:.1f}s! (Type 'exit' to quit)")
print("=" * 80 + "\n")

# ==============================================================================
# 3. 交互式聊天循环
# ==============================================================================
while True:
    try:
        user_input = input("🧠 You: ")
        if user_input.strip().lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break
        if not user_input.strip():
            continue

        messages = [{"role": "user", "content": user_input}]
        chat_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([chat_prompt], return_tensors="pt")

        t_gen = time.time()
        with torch.no_grad():
            generated_ids = m_large.generate(
                **model_inputs,
                max_new_tokens=128,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        new_tokens = generated_ids[0, model_inputs.input_ids.size(1):]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        elapsed = time.time() - t_gen
        tok_per_sec = len(new_tokens) / max(elapsed, 1e-6)

        print(f"🤖 7.6B (Step-0): {response}")
        print(f"   ⏱️  [{len(new_tokens)} tokens in {elapsed:.2f}s | {tok_per_sec:.1f} tok/s]\n" + "-" * 60 + "\n")

    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        break
