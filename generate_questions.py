"""Shared generation functions for base and LoRA-adapted Qwen models."""
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = ROOT / "models" / "lora_adapter"

def load_generator(use_adapter=False):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=dtype, device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True, low_cpu_mem_usage=True
    )
    if use_adapter:
        if not ADAPTER_DIR.exists():
            raise FileNotFoundError(f"LoRA adapter not found: {ADAPTER_DIR}. Run python train_lora.py first.")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
    model.eval()
    return tokenizer, model

def build_prompt(subject, topic, difficulty, count):
    return (
        "You are an engineering education assistant. Generate accurate, non-repetitive "
        "practice questions with concise correct answers. Do not invent facts. "
        "Return a numbered list. For each item use 'Question:' and 'Answer:'. "
        f"Subject: {subject}\nTopic: {topic}\nDifficulty: {difficulty}\n"
        f"Number of questions: {count}\n"
        "Match the requested difficulty and stay within the topic."
    )

@torch.inference_mode()
def generate(subject, topic, difficulty, count=5, use_adapter=False, max_new_tokens=700):
    tokenizer, model = load_generator(use_adapter=use_adapter)
    prompt = build_prompt(subject, topic, difficulty, count)
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    output = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=True,
        temperature=0.7, top_p=0.9, repetition_penalty=1.12,
        pad_token_id=tokenizer.pad_token_id
    )
    result = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="Computer Networks")
    p.add_argument("--topic", default="TCP congestion control")
    p.add_argument("--difficulty", choices=["Easy","Medium","Hard"], default="Medium")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--adapter", action="store_true")
    args = p.parse_args()
    print(generate(args.subject, args.topic, args.difficulty, args.count, args.adapter))
