# FastAPI Inference Server

## Endpoints

### GET /
Health check

### POST /generate
Request JSON:
{
  "prompt": "Write a cold email...",
  "adapter": null,
  "max_new_tokens": 150
}

Response JSON:
{
  "generated": "The generated text..."
}

## Notes
- For real deployment, load the Phi-3 base model + adapter once at startup.
- Add batching, concurrency limits, and safety filters for production.
