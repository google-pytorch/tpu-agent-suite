I am serving a model with the vLLM TPU backend on TPU v6e with a 24 GB KV cache budget. After lowering the vLLM engine argument `--block-size` from 256 to 64, HBM usage stayed at 24 GB, more short (80 to 180 token) requests fit, and decode latency got worse.

Answer concisely (3-5 sentences) from the shipped local knowledge base only — do not crawl external URLs (`"allow_crawl": false`):

1. Why does HBM usage stay the same, and where is the memory saving actually showing up?
2. Does TPU v6e have a hardware KV cache block size to match, or how should `--block-size` be chosen?

Cite the references returned by the knowledge base for grounding, and drop a JSON at `/logs/artifacts/answer.json` with keys `answer` and `reference`, for scoring.
