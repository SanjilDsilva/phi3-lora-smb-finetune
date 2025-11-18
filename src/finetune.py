#!/usr/bin/env python3
"""Training entrypoint.

This script supports:
- --test_run : runs a tiny, CPU-friendly sanity check using sshleifer/tiny-gpt2
- Production comments show how to run QLoRA on a GPU with accelerate (commented)
"""
import argparse
from pathlib import Path
from typing import List, Dict

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling

from src.utils import load_jsonl, ensure_dir, print_banner
from src.hf_compat import load_tokenizer, load_base_model

# IMPORTANT: disable wandb by setting report_to='none' in TrainingArguments (used below)

def format_instruction(item: Dict[str,str]) -> str:
    inst = item.get("instruction","")
    inp = item.get("input","")
    if inp:
        return f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n### Response:\n"
    return f"### Instruction:\n{inst}\n\n### Response:\n"

def prepare_lm_examples(data: List[Dict], tokenizer, max_length: int = 512):
    examples = []
    eos = tokenizer.eos_token_id
    for item in data:
        prompt = format_instruction(item)
        output = item.get("output","")
        full = prompt + output
        ids = tokenizer.encode(full, add_special_tokens=False)
        # In a real pipeline you'd apply truncation, sliding windows, etc.
        labels = ids.copy()
        examples.append({"input_ids": ids, "labels": labels})
    return examples

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, examples):
        self.examples = examples
    def __len__(self):
        return len(self.examples)
    def __getitem__(self, idx):
        item = self.examples[idx]
        return {k: torch.tensor(v, dtype=torch.long) for k,v in item.items()}

def run_test_sanity_check(dataset_path: str, output_dir: str):
    print_banner('TEST RUN: tiny sanity check')
    demo_model = "sshleifer/tiny-gpt2"
    tokenizer = load_tokenizer(demo_model)
    raw = load_jsonl(dataset_path)[:6]
    examples = prepare_lm_examples(raw, tokenizer)
    ds = SimpleDataset(examples)

    model = AutoModelForCausalLM.from_pretrained(demo_model)
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        num_train_epochs=1,
        logging_steps=5,
        save_strategy='no',
        report_to='none'  # ensure we don't invoke wandb during tests
    )
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(model=model, args=training_args, train_dataset=ds, data_collator=data_collator)

    trainer.train()
    ensure_dir('experiments/test_run')
    with open('experiments/test_run/notes.txt','w') as f:
        f.write('Sanity test completed.\n')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_run', action='store_true', help='Run tiny sanity check locally (CPU-friendly).')
    parser.add_argument('--dataset_path', type=str, default='data/training_data.jsonl')
    parser.add_argument('--output_dir', type=str, default='adapters/phi3-smb-qlora-v1')
    args = parser.parse_args()

    if args.test_run:
        run_test_sanity_check(args.dataset_path, args.output_dir)
        return

    # Production note (commented): QLoRA full-run command example
    # accelerate launch --config_file accelerate_config.yaml src/finetune.py --dataset_path data/training_data.jsonl --output_dir adapters/phi3-smb-qlora-v1 --mode qlora
    print('Full QLoRA/LoRA training should be executed on GPU nodes with accelerate. See README for exact commands.')

if __name__ == '__main__':
    main()
