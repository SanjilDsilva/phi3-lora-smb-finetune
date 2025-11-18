"""A small FastAPI wrapper to demonstrate how the adapter would be served.

This is intentionally lightweight — for serving a real adapter, you would load
the base model and the adapter in memory and implement batching, concurrency, and safety.
"""
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from src.inference import load_model_and_tokenizer, generate

app = FastAPI(title='Phi3 LoRA Inference')

class GenRequest(BaseModel):
    prompt: str
    adapter: Optional[str] = None
    max_new_tokens: int = 150

@app.get('/')
def health():
    return {'status':'ok', 'note':'Adapter serving placeholder'}

@app.post('/generate')
def gen(req: GenRequest):
    # NOTE: This is a placeholder route. Loading large models in API servers
    # must be done once at startup and ideally on GPU machines.
    tokenizer, model = load_model_and_tokenizer('sshleifer/tiny-gpt2', adapter_dir=None)
    out = generate(req.prompt, tokenizer, model, max_new_tokens=req.max_new_tokens)
    return {'generated': out}
