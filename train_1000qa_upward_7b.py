import os
import sys
import json
import time
import math
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# 0. 全局配置 (1,000 Q&A Pairs, 3 Epochs = 300 Steps)
# ==============================================================================
QA_FILE = "teacher_qa_1000.json"          # 如在上一级目录请改为 "../teacher_qa_1000.json"
SAVE_DIR = "./qwen2.5-7B-upward-1000qa"   # 训练后保存的模型目录
NUM_SAMPLES = 1000
BATCH_SIZE = 10
STEPS = 300                               # 1000 条样本 * 3 epochs / batch 10 = 300 步
LR = 1.5e-5                               # 稳健继续训练学习率，保护原有语义不遗忘

t0 = time.time()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CALC_DTYPE = torch.float32
TRAIN_DTYPE = torch.bfloat16

if DEVICE == "cpu":
    torch.set_num_threads(os.cpu_count() or 16)

print("=" * 90, flush=True)
print(f"🦃 THANKSGIVING RUN: 1,000-QA UPWARD ISOMETRIC 7.6B TRAINING | DEVICE: {DEVICE} ({TRAIN_DTYPE})", flush=True)
print("=" * 90, flush=True)

if not os.path.exists(QA_FILE):
    raise FileNotFoundError(f"❌ '{QA_FILE}' not found! Please check the path.")

SMALL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE_ID = "Qwen/Qwen2.5-7B-Instruct"

# ==============================================================================
# 1. 加载 0.5B 小模型 & 创建零权重的 7.6B 大模型架构
# ==============================================================================
print("\n⏳ [1/5] Loading Small Model (0.5B) & Empty 7.6B Skeleton...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(SMALL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

m_small = AutoModelForCausalLM.from_pretrained(SMALL_ID, dtype=CALC_DTYPE).eval()

cfg_large = AutoConfig.from_pretrained(LARGE_ID)
cfg_large.vocab_size = m_small.config.vocab_size
cfg_large.tie_word_embeddings = False
cfg_large.use_cache = False
cfg_large.rms_norm_eps = m_small.config.rms_norm_eps * (m_small.config.hidden_size / cfg_large.hidden_size)

torch.manual_seed(42)
m_large = AutoModelForCausalLM.from_config(cfg_large).to(dtype=CALC_DTYPE)
m_large.generation_config = m_small.generation_config

# ==============================================================================
# 2. 执行闭式正交等距嵌入 (Step = 0)
# ==============================================================================
print("⏳ [2/5] Synthesizing all 7.6B parameters mathematically from 0.5B...", flush=True)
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

del m_small
m_large = m_large.to(device=DEVICE, dtype=TRAIN_DTYPE)
if DEVICE == "cuda":
    m_large.gradient_checkpointing_enable()
print(f"   ✅ 7.6B Model synthesized in {time.time() - t0:.1f}s.", flush=True)

# ==============================================================================
# 3. 加载全部 1,000 条 Q&A 样本
# ==============================================================================
print(f"⏳ [3/5] Tokenizing {NUM_SAMPLES} Q&A pairs from '{QA_FILE}'...", flush=True)
with open(QA_FILE, "r", encoding="utf-8") as f:
    qa_pairs = json.load(f)[:NUM_SAMPLES]

tokenizer.padding_side = "right"
samples = []
for q_str, a_str in qa_pairs:
    qp = tokenizer.apply_chat_template([{"role": "user", "content": q_str}], tokenize=False, add_generation_prompt=True)
    q_len = tokenizer([qp], return_tensors="pt").input_ids.size(1)
    ft = tokenizer.apply_chat_template(
        [{"role": "user", "content": q_str}, {"role": "assistant", "content": a_str}],
        tokenize=False,
    )
    f_ids = tokenizer([ft], return_tensors="pt", truncation=True, max_length=256).input_ids.squeeze(0)
    lbl = f_ids.clone()
    lbl[:q_len] = -100
    samples.append((f_ids, lbl))

N = len(samples)
print(f"   ✅ Ready to train on {N} samples.", flush=True)

# ==============================================================================
# 4. 开始 300 步训练并记录完整收敛曲线
# ==============================================================================

os.makedirs(SAVE_DIR, exist_ok=True)
optimizer = torch.optim.AdamW(m_large.parameters(), lr=LR, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=1e-6)
loss_history = []

print(f"\n🚀 [4/5] Training on {N} Q&A pairs for {STEPS} steps (Batch={BATCH_SIZE}, LR={LR})...", flush=True)
for step in range(1, STEPS + 1):
    t_s = time.time()
    idx = torch.randperm(N)[:BATCH_SIZE].tolist()
    chunk = [samples[i] for i in idx]
    max_l = max(x[0].size(0) for x in chunk)

    p_in = torch.full((BATCH_SIZE, max_l), tokenizer.pad_token_id, dtype=torch.long, device=DEVICE)
    p_lbl = torch.full((BATCH_SIZE, max_l), -100, dtype=torch.long, device=DEVICE)
    p_mask = torch.zeros((BATCH_SIZE, max_l), dtype=torch.long, device=DEVICE)
    for i, (inp, lbl) in enumerate(chunk):
        L = inp.size(0)
        p_in[i, :L] = inp.to(DEVICE)
        p_lbl[i, :L] = lbl.to(DEVICE)
        p_mask[i, :L] = 1

    m_large.train()
    optimizer.zero_grad()
    out = m_large(input_ids=p_in, attention_mask=p_mask, labels=p_lbl)
    loss_val = out.loss.item()
    out.loss.backward()

    grad_l28_o = m_large.model.layers[-1].self_attn.o_proj.weight.grad.norm().item()
    grad_l28_down = m_large.model.layers[-1].mlp.down_proj.weight.grad.norm().item()

    torch.nn.utils.clip_grad_norm_(m_large.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()

    loss_history.append({"step": step, "loss": round(loss_val, 5), "grad_l28_o": round(grad_l28_o, 5)})
    print(
        f"   ↳ Step [{step:03d}/{STEPS}] | Loss: {loss_val:.4f} | "
        f"GradNorm(L28_O): {grad_l28_o:.4f} | GradNorm(L28_Down): {grad_l28_down:.4f} | "
        f"Time: {time.time() - t_s:.2f}s",
        flush=True,
    )

    if step % 100 == 0 and step < STEPS:
        ckpt_sub = os.path.join(SAVE_DIR, f"checkpoint-{step}")
        m_large.save_pretrained(ckpt_sub)
        tokenizer.save_pretrained(ckpt_sub)
        print(f"   💾 Intermediate checkpoint saved to '{ckpt_sub}'", flush=True)

# ==============================================================================
# 5. 保存最终模型 & 打印自动测试校验结果
# ==============================================================================
print("\n⏳ [5/5] Saving final trained 7.6B model & running post-training verification...", flush=True)
m_large.eval()
cfg_large.use_cache = True
m_large.config.use_cache = True
m_large.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

def ask_model(prompt_text):
    chat_p = tokenizer.apply_chat_template([{"role": "user", "content": prompt_text}], tokenize=False, add_generation_prompt=True)
    m_in = tokenizer([chat_p], return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        gen = m_large.generate(**m_in, max_new_tokens=96, do_sample=False, temperature=None, top_p=None, top_k=None)
    return tokenizer.decode(gen[0, m_in.input_ids.size(1):], skip_special_tokens=True).strip()

# 测试 1: 完全未出现在 1000 条训练集中（生成数据时特意过滤掉了 san francisco）的旧知识保留能力
ans_sf = ask_model("where is San Francisco?")
# 测试 2: 训练集中第 1 条新指令样本的学习效果
q1_train = qa_pairs[0][0]
ans_q1 = ask_model(q1_train)

init_avg_loss = sum(x["loss"] for x in loss_history[:5]) / 5.0
final_avg_loss = sum(x["loss"] for x in loss_history[-5:]) / 5.0

summary = {
    "initial_5step_avg_loss": round(init_avg_loss, 4),
    "final_5step_avg_loss": round(final_avg_loss, 4),
    "loss_reduction": round(init_avg_loss - final_avg_loss, 4),
    "total_elapsed_minutes": round((time.time() - t0) / 60.0, 2),
    "unseen_retention_test_prompt": "where is San Francisco?",
    "unseen_retention_test_answer": ans_sf,
    "trained_q1_prompt": q1_train,
    "trained_q1_answer": ans_q1,
    "history": loss_history,
}
with open(os.path.join(SAVE_DIR, "training_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 90, flush=True)
print("🎉 1,000-QA TRAINING COMPLETE! CONVERGENCE & RETENTION REPORT", flush=True)
print("=" * 90, flush=True)
print(f"   • Model Saved To             : {SAVE_DIR}", flush=True)
print(f"   • Initial Loss (First 5 avg) : {init_avg_loss:.4f}", flush=True)
print(f"   • Final Loss   (Last 5 avg)  : {final_avg_loss:.4f}  (Delta: -{init_avg_loss - final_avg_loss:.4f})", flush=True)
print(f"   • Total Runtime              : {(time.time() - t0) / 60.0:.1f} mins", flush=True)
print("-" * 90, flush=True)
print("🧪 [Test 1 - Unseen Knowledge Retention] Prompt: 'where is San Francisco?'")
print(f"🤖 Response: {ans_sf}\n")
print(f"🧪 [Test 2 - Trained Sample #1] Prompt: '{q1_train}'")
print(f"🤖 Response: {ans_q1}")
print("=" * 90, flush=True)




