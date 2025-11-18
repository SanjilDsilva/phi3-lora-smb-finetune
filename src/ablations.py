"""Ablation harness for running LoRA hyperparameter sweeps.

This module is a scaffold that generates combinations and writes simple job specs.
Actual execution should be done in the cloud via batch jobs.
"""
import itertools
import json
from src.utils import ensure_dir

def generate_sweep(rs=[8,16,32], alphas=[16,32,64], dropouts=[0.0,0.05]):
    combos = list(itertools.product(rs, alphas, dropouts))
    jobs = []
    for r,a,d in combos:
        jobs.append({'r': r, 'alpha': a, 'dropout': d})
    ensure_dir('experiments/ablations')
    with open('experiments/ablations/sweep_jobs.json','w') as f:
        json.dump(jobs, f, indent=2)
    print(f'Wrote {len(jobs)} ablation jobs to experiments/ablations/sweep_jobs.json')
