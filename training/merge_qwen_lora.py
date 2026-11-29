#!/usr/bin/env python3
"""Merge the trained NYXVAULT LoRA adapter into the official Qwen base model."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default="outputs/nyxvault-qwen25-lora/final_adapter")
    parser.add_argument("--output-dir", default="outputs/nyxvault-qwen25-merged")
    args = parser.parse_args()

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    tuned = PeftModel.from_pretrained(base, args.adapter)
    merged = tuned.merge_and_unload(safe_merge=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True, max_shard_size="2GB")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=False)
    tokenizer.save_pretrained(output)
    print("Merged NYXVAULT model written to:", output)


if __name__ == "__main__":
    main()
