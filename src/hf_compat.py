"""Small compatibility helpers for loading tokenizers and models consistently.
These helpers are intentionally simple — they focus on readability and safety when
the full models are only used in cloud/GPU environments.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Tuple

def load_tokenizer(model_name: str, trust_remote_code: bool = True):
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    # Ensure pad token exists for trainer/data collator
    if getattr(tok, 'pad_token', None) is None:
        tok.pad_token = tok.eos_token
    return tok

def load_base_model(model_name: str, device_map: str = None):
    # Note: For demo/test runs we expect CPU or tiny models.
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    load_kwargs = {"torch_dtype": dtype}
    if device_map:
        load_kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    return model
