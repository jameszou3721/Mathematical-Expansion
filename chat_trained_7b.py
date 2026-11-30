import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "./qwen2.5-7B-upward-1000qa"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

if DEVICE == "cpu":
    torch.set_num_threads(os.cpu_count() or 16)

print(f"🔮 Loading Trained 7.6B Model from: {MODEL_PATH} on {DEVICE} ({DTYPE})...", flush=True)
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=DTYPE).to(DEVICE)
model.eval()
print(f"✅ Loaded in {time.time() - t0:.2f}s!", flush=True)

print("\n" + "=" * 65)
print("🎉 LIVE CHAT READY: TRAINED 7.6B UPWARD MODEL (Type 'exit' to quit)")
print("=" * 65 + "\n")

while True:
    try:
        user_input = input("🧠 You: ")
        if user_input.strip().lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break
        if not user_input.strip():
            continue

        messages = [{"role": "user", "content": user_input}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(DEVICE)

        t_gen = time.time()
        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=160,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )

        new_tokens = generated_ids[0, model_inputs.input_ids.size(1):]
        response = tokenizer.batch_decode([new_tokens], skip_special_tokens=True)[0].strip()
        elapsed = time.time() - t_gen
        print(f"🤖 Trained 7.6B: {response}")
        print(f"   ⏱️  [{len(new_tokens)} tokens in {elapsed:.2f}s | {len(new_tokens)/max(elapsed, 1e-6):.1f} tok/s]\n" + "-" * 65 + "\n")

    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        break
