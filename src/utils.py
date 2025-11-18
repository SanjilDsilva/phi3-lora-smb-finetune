"""Utility helpers for the repo: IO, YAML, simple logging helpers."""
import os
import json
import yaml
from pathlib import Path
from typing import Any

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def load_jsonl(path: str):
    items = []
    with open(path, "r", encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def save_json(path: str, data: Any):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding='utf-8') as f:
        json.dump(data, f, indent=2)

def load_yaml(path: str):
    with open(path, "r", encoding='utf-8') as f:
        return yaml.safe_load(f)

def print_banner(text: str):
    line = '=' * (len(text) + 4)
    print(f"\n{line}\n| {text} |\n{line}\n")
