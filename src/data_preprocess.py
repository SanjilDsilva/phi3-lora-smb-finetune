"""Data preprocessing helpers: cleaning, tokenization helpers, and small utilities.
These are intentionally small and readable for teaching and interview explanation.
"""
import re

def clean_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r'\s+', ' ', s)
    return s

def example_normalize(item: dict) -> dict:
    item['instruction'] = clean_text(item.get('instruction',''))
    item['input'] = clean_text(item.get('input',''))
    item['output'] = clean_text(item.get('output',''))
    return item
