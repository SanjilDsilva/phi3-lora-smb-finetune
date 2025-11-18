"""Small utility to produce a human-readable training report from metrics/logs.
This is intended for reviewers and hiring managers: quick summary of experiments.
"""
import json
from src.utils import load_jsonl

def summarize_run(metrics_path='experiments/run_01_qlora/metrics.json'):
    try:
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
    except FileNotFoundError:
        print('Metrics file not found:', metrics_path)
        return
    print('--- Experiment Summary ---')
    for k,v in metrics.items():
        print(f'{k}: {v}')
    print('-------------------------')
