#!/usr/bin/env python3
"""QLoRA fine-tuning for Qwen2.5-1.5B-Instruct using prepared chat JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


class ChatCompletionCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id

    def __call__(self, features):
        max_len = max(len(item["input_ids"]) for item in features)
        input_rows, label_rows, mask_rows = [], [], []
        for item in features:
            missing = max_len - len(item["input_ids"])
            input_rows.append(item["input_ids"] + [self.pad_id] * missing)
            label_rows.append(item["labels"] + [-100] * missing)
            mask_rows.append(item["attention_mask"] + [0] * missing)
        return {
            "input_ids": torch.tensor(input_rows, dtype=torch.long),
            "labels": torch.tensor(label_rows, dtype=torch.long),
            "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        }


def read_rows(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            if isinstance(row, dict) and isinstance(row.get("messages"), list):
                rows.append(row)
    if not rows:
        raise ValueError(f"No valid chat records found in {path}")
    return rows


def tokenize_rows(rows, tokenizer, max_length: int):
    result = []
    rejected = 0
    for row in rows:
        messages = row["messages"]
        if len(messages) < 3 or messages[-1].get("role") != "assistant":
            rejected += 1
            continue
        full_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
        )
        prompt_ids = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(full_ids, torch.Tensor):
            full_ids = full_ids.tolist()
        if isinstance(prompt_ids, torch.Tensor):
            prompt_ids = prompt_ids.tolist()
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("Qwen chat template prompt is not a prefix of the full training sequence.")
        if len(full_ids) > max_length:
            # Retain the most recent context while keeping the assistant target.
            cut = len(full_ids) - max_length
            full_ids = full_ids[cut:]
            prompt_mask_length = max(0, min(len(prompt_ids), len(full_ids) + cut) - cut)
        else:
            prompt_mask_length = len(prompt_ids)
        if prompt_mask_length >= len(full_ids):
            rejected += 1
            continue
        labels = list(full_ids)
        labels[:prompt_mask_length] = [-100] * prompt_mask_length
        result.append({
            "input_ids": list(full_ids),
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        })
    if not result:
        raise ValueError("All chat rows were rejected during tokenization.")
    print(f"Tokenized {len(result)} records; rejected {rejected}; max_length={max_length}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-file", default="artifacts/qwen_sft.jsonl")
    parser.add_argument("--eval-file", default="artifacts/qwen_sft_eval.jsonl")
    parser.add_argument("--output-dir", default="outputs/nyxvault-qwen25-lora")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("QLoRA requires a CUDA GPU. Select a Colab T4/L4/A10 GPU runtime.")
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_rows = tokenize_rows(read_rows(Path(args.train_file)), tokenizer, args.max_length)
    eval_rows = tokenize_rows(read_rows(Path(args.eval_file)), tokenizer, args.max_length)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        max_grad_norm=0.3,
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_rows,
        eval_dataset=eval_rows,
        data_collator=ChatCompletionCollator(tokenizer),
    )
    trainer.train()
    output = Path(args.output_dir) / "final_adapter"
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    metrics = trainer.evaluate()
    (output / "training_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("NYXVAULT QLoRA adapter saved to:", output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
