import json
import math
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path("logs/requests.jsonl")

MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-6.2-sol": (2.00, 10.00),
    "qwen3:1.7b": (0.00, 0.00)
}

def estimate_cost_usd(model:str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.00, 0.00))
    cost = (prompt_tokens/1_000_000) * in_price + (completion_tokens/1_000_000) * out_price
    return round(cost, 4)

def calculate_costs(tier_used: str, model_used: str, usage: dict, cloud_model: str) -> dict:
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    
    baseline_cloud = estimate_cost_usd(cloud_model, prompt_tokens, completion_tokens)
    actual = 0.0 if tier_used in ("local", "cache")  else estimate_cost_usd(model_used, prompt_tokens, completion_tokens)
    savings = round(max(0.0, baseline_cloud - actual), 8)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "actual_cost_usd": actual,
        "baseline_cloud_cost_usd": baseline_cloud,
        "savings_usd": savings,
    }

def log_request(record: dict) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}

        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as exc:
        print(f"[warn] Telemetry write skipped: {exc}")

def summarize_metrics() -> dict:
    if not LOG_PATH.exists():
        return {"total_requests": 0}

    records = [json.loads(line) for line in LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        return {"total_requests": 0}

    total = len(records)
    cache_hits = sum(1 for r in records if r.get("cache_hit"))
    fallbacks = sum(1 for r in records if r.get("fallback_used"))

    tier_counts: dict[str, int] = {}
    for r in records:
        t = r.get("tier_used", "unknown")
        tier_counts[t] = tier_counts.get(t, 0) + 1

    actual_total = round(sum(r.get("actual_cost_usd", 0.0) for r in records), 6)
    baseline_total = round(sum(r.get("baseline_cloud_cost_usd", 0.0) for r in records), 6)
    savings_total = round(sum(r.get("savings_usd", 0.0) for r in records), 6)
    savings_pct = round((savings_total/baseline_total)*100, 1) if baseline_total > 0 else 0.0

    latencies = sorted(r.get("latency_ms", 0.0) for r in records)
    p95_idx = min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)

    return {
        "total_requests": total,
        "tier_counts": tier_counts,
        "cache_hits": cache_hits,
        "cache_hit_rate_pct": round((cache_hits / total) * 100, 1),
        "fallback_count": fallbacks,
        "avg_latency_ms": round(sum(latencies) / total, 2),
        "p95_latency_ms": round(latencies[p95_idx], 2),
        "total_actual_cost_usd": actual_total,
        "total_baseline_cloud_cost_usd": baseline_total,
        "total_savings_usd": savings_total,
        "cost_savings_pct": savings_pct,
    }
