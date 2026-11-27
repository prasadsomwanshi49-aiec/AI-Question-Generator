"""Actual LoRA fine-tuning for Qwen2.5-0.5B-Instruct on the evolved dataset."""
from pathlib import Path
import argparse
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_FILE = ROOT / "dataset" / "evolved_instructions.csv"
OUT_DIR = ROOT / "models" / "lora_adapter"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()

    if not DATA_FILE.exists():
        raise FileNotFoundError("Run prepare_data.py and generate_evolved_data.py first.")
    if not torch.cuda.is_available():
        print("CUDA GPU not detected: training will use CPU and may be very slow.")
    df = pd.read_csv(DATA_FILE).dropna(subset=["instruction","answer"])
    # Keep a held-out split out of training; evaluation script uses the cleaned dataset separately.
    examples = []
    for _, row in df.iterrows():
        messages = [
            {"role":"user","content":str(row["instruction"])},
            {"role":"assistant","content":str(row["answer"])}
        ]
        examples.append(messages)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        bias="none"
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    def tokenize(batch):
        texts = []
        for conversation in batch["messages"]:
            formatted = tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            )
            texts.append(formatted)
        return tokenizer(texts, truncation=True, max_length=args.max_length)

    dataset = Dataset.from_dict({"messages": examples})
    tokenized = dataset.map(tokenize, batched=True, remove_columns=["messages"])
    training_args = TrainingArguments(
        output_dir=str(ROOT / "models" / "training_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to="none",
        remove_unused_columns=False
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized, data_collator=collator)
    trainer.train()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f"LoRA adapter saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
