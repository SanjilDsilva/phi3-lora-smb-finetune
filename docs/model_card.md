# Model Card — phi3-smb-qlora-v1

## Overview
A LoRA/QLoRA adapter built on top of microsoft/phi-3-mini-4k-instruct for:
- Highly personalized SMB cold emails
- Automation workflow suggestions
- Practical business outreach generation

## Intended Use
- Small/medium business outreach automation
- Personalized email writing
- Workflow suggestion and structure

## Training Data
Dataset: `data/training_data.jsonl`
- 50 curated examples across SMB types (bakeries, salons, coaches, travel agencies)
- Instruction/Input/Output format (Alpaca-style)

Validation: `data/validation_data.jsonl`
- 10 held-out samples

No PII included.

## Evaluation
Scripts: `src/evaluate.py`
Metrics included:
- BERTScore
- ROUGE-L
- Embedding cosine similarity

Example metrics stored in:
`experiments/run_01_qlora/metrics.json`

## Limitations
- Not trained on real customer e-mails
- Does not ensure compliance with regional outreach laws
- Should not be used for unsolicited mass messaging

## Ethical Considerations
- Avoid exploiting personal data
- Respect consent-based marketing practices
- Consider fairness, tone, and cultural sensitivity

