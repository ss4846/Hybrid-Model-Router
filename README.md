# Hybrid Local-Cloud Model Router

An OpenAI-compatible FastAPI gateway that dynamically routes LLM requests across a **Redis Stack semantic cache**, a **local Ollama SLM (`qwen3:1.7b`)**, and **OpenAI (`gpt-6.2-sol`)**—balancing API cost, latency, and data privacy.

## Architecture

```text
POST /v1/chat/completions
        │
        ▼
┌──────────────────────────────┐
│ Stage 1: Deterministic Guard │──► PII (email / sk- key / SSN) ──► Force Local (no cache)
│ (src/router/guards.py)       │──► Oversized (>12k chars)      ──► Force Cloud (no cache)
└──────────────┬───────────────┘
               ▼  (router/auto)
┌──────────────────────────────┐
│ Single Embed Call            │  Ollama `nomic-embed-text` (768-dim)
│ (reused by Cache & Router)   │  Fail-open if unavailable
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Stage 2A: Semantic Cache     │──► HIT (cosine sim ≥ threshold) ──► Return cached ($0)
│ Redis Stack (FLAT, FLOAT32)  │
└──────────────┬───────────────┘
               ▼  (MISS / multi-turn)
┌──────────────────────────────┐
│ Stage 2B: Centroid Router    │──► margin < 0.02  ──► Local (`qwen3:1.7b`)
│ (config/route_anchors.yaml)  │──► margin ≥ 0.02  ──► Cloud (`gpt-6.2-sol`)
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Dispatch + PII-Safe Failover │──► Never fails over across a Stage 1 guard rule
│ Cost Telemetry (JSONL)       │──► Cache write-back + GET /metrics
└──────────────────────────────┘
```

## Key Features

- **OpenAI-compatible API (`/v1/chat/completions`)** with grouped `router_metadata` (`tier_used`, `model_used`, `cache_hit`, `fallback_used`, `route_reasons`, `latency_ms`, and USD cost/savings).
- **Privacy-first routing:** Compiled regex guards detect emails, OpenAI API keys (`sk-...`), and SSNs before caching or routing, forcing sensitive prompts local and blocking cloud failover for guarded traffic.
- **Single-embed semantic caching & classification:** Reuses one 768-dim `nomic-embed-text` vector for both RediSearch `KNN 1` cache lookup and embedding-centroid complexity scoring (`margin = cloud_score - local_score`).
- **Fail-open optimization layers:** Outages in Redis or the embedding endpoint log warnings and skip the optimization layer rather than dropping user requests.
- **Cost & latency observability (`GET /metrics`):** Logs every request to `logs/requests.jsonl` and aggregates tier distribution, cache hit rate, fallback count, avg/p95 latency, and estimated USD savings.

## Benchmark Results (20-Prompt Evaluation)

Run locally via `scripts/benchmark.py` (6 simple, 6 complex, 5 paraphrased repeats, 3 PII prompts) on a laptop with a 2 GB NVIDIA MX450 GPU:

| Metric | Measured Result |
| :--- | :--- |
| Routing accuracy | `20/20 (100%)` |
| PII containment (kept local) | `3/3 (100%)` |
| Semantic cache hit rate | `25% (100%)` |
| Avg latency — Cache / Cloud / Local | `87.8 ms` / `14108.8 ms` / `30135.5 ms` |
| Overall latency — Avg / p95 | `17815.57 ms` / `69270.26 ms` |
| Actual cost vs. always-cloud baseline | `$0.0547` vs. `$0.1351` (`$0.0804 (59.5%)` saved) |

*Early single-pair spot check:* repeating a paraphrased firewall prompt dropped latency from `23,079 ms` to `836 ms` (`27.6x` faster, `0.9023` cosine similarity).

## Engineering Tradeoffs & Known Limitations

- **Raw `httpx` over vendor SDKs:** Keeps the gateway thin with explicit timeouts, zero hidden retry latency during failover, and uniform dict-based forwarding across providers.
- **Local reasoning model latency:** `qwen3:1.7b` generates internal reasoning tokens, which pushed a heavy PII-forced architecture prompt to ~262s on a 2 GB MX450 (prompting a `300s` local read timeout). Replacing it with a non-reasoning SLM or disabling thinking mode—and adding PII redaction—are natural next optimizations.
- **Embedding overhead on cache hits:** Redis vector lookup itself is sub-millisecond; most of the ~836 ms cache-hit latency comes from calling `nomic-embed-text` over Ollama HTTP. Running a compact ONNX encoder in-process would reduce cache hits to tens of milliseconds.
- **Cost baseline approximation:** `baseline_cloud_cost_usd` estimates always-cloud spend from the returned `completion_tokens`, which slightly overstates hypothetical cloud output for local `qwen3:1.7b` responses containing reasoning tokens.

## Project Structure

```text
config/route_anchors.yaml    # Local & cloud example prompts for centroid routing
scripts/benchmark.py         # 20-prompt end-to-end evaluation harness
src/
├── config.py                # Typed pydantic-settings config (.env)
├── main.py                  # FastAPI gateway, lifespan hooks, failover, /metrics
├── providers/
│   ├── cloud_client.py      # OpenAI Chat Completions client (httpx)
│   └── local_ollama.py      # Ollama Chat Completions client (httpx)
└── router/
    ├── guards.py            # Stage 1 deterministic PII & length guards
    ├── embeddings.py        # nomic-embed-text client & cosine similarity
    ├── semantic_cache.py    # Stage 2A Redis Stack vector index (FLAT, COSINE)
    ├── classifier.py        # Stage 2B embedding centroid router
    └── telemetry.py         # Cost estimation, JSONL logging, /metrics summary
```

## Quickstart

```bash
git clone [https://github.com/ss4846/Hybrid-Model-Router.git](https://github.com/ss4846/Hybrid-Model-Router.git)
cd Hybrid-Model-Router

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Start Redis Stack & pull local models
docker compose up -d
ollama pull qwen3:1.7b
ollama pull nomic-embed-text

# Configure environment (.env is gitignored)
cat << 'EOF' > .env
OPENAI_API_KEY=sk-proj-your-key-here
CLOUD_MODEL=gpt-6.2-sol
LOCAL_MODEL=qwen3:1.7b
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=nomic-embed-text
EOF

# Run the gateway
uvicorn src.main:app --port 8000
```