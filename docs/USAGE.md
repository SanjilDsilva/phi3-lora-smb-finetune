# Usage Guide

## Local CPU Sanity Run
Run a tiny model sanity test:

    python -m src.finetune --test_run

This:
- Loads sshleifer/tiny-gpt2
- Processes 5–6 samples
- Writes logs to experiments/test_run/

## Full GPU QLoRA Training
Run on a GPU machine:

    accelerate launch --config_file accelerate_config.yaml \
      src/finetune.py --dataset_path data/training_data.jsonl \
      --output_dir adapters/phi3-smb-qlora-v1

Requires:
- bitsandbytes
- CUDA
- A100/L40s-class GPU

## Inference (adapter)
    python src/inference.py

## Docker
    make docker-build
    make docker-run

## CI/CD
A GitHub Actions workflow is included to:
- Lint python files
- Build docker image
