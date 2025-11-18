"""Inference helpers that load base model and optional PEFT adapter.

This module keeps inference code small and easy to inspect. For demo usage, the
test-run will use tiny models. For full usage, swap the model_name for Phi-3.
"""
from typing import Tuple, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from peft import PeftModel
    _PEFT_AVAILABLE = True
except Exception:
    _PEFT_AVAILABLE = False

def load_model_and_tokenizer(base_model: str, adapter_dir: Optional[str] = None) -> Tuple:
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model)
    if adapter_dir and _PEFT_AVAILABLE:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return tokenizer, model

def generate(prompt: str, tokenizer, model, max_new_tokens: int = 200) -> str:
    inputs = tokenizer(prompt, return_tensors='pt')
    inputs = {k: v.to(next(model.parameters()).device) for k,v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0], skip_special_tokens=True)
