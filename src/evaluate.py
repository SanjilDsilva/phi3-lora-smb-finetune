"""Simple evaluation script that compares predictions to references.
This is intentionally small — a full evaluation would require a real adapter.
"""
import json
from src.utils import load_jsonl, save_json
from src.inference import load_model_and_tokenizer, generate

def run_eval(adapter_dir: str = None):
    # This function is primarily a placeholder for the repo's evaluation pipeline.
    data = load_jsonl('data/validation_data.jsonl')
    # For demonstration we will not actually load phi-3. Instead, the structure is shown.
    results = []
    for item in data:
        prompt = item.get('instruction') + '\n' + item.get('input','')
        # predicted = generate(prompt, tokenizer, model)  # would be used with real model
        predicted = 'PREDICTED_TEXT_PLACEHOLDER'
        results.append({'prompt': prompt, 'predicted': predicted, 'reference': item.get('output')})
    save_json('experiments/run_01_qlora/eval_results.json', results)
    # Save a small summary
    summary = {'n': len(results), 'note': 'Placeholder evaluation — replace with real runs on GPU.'}
    save_json('experiments/run_01_qlora/eval_summary.json', summary)
    print('Evaluation artifacts written to experiments/run_01_qlora/')
