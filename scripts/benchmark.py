import asyncio
import time
import httpx

BASE_URL = "http://localhost:8000"

#(category, expected_tier, prompt)
PROMPTS: list[tuple[str, str, str]] = [
    # 6 Simple prompts (expected: local via centroid)
    ("simple", "local", "What does DNS stand for in one sentence?"),
    ("simple", "local", "What does JSON stand for?"),
    ("simple", "local", "Explain what a firewall does in one sentence."),
    ("simple", "local", "Write a short one-line Python lambda to square a number."),
    ("simple", "local", "What HTTP status code means Not Found?"),
    ("simple", "local", "Convert 'send me the file asap' into polite professional English."),

    # 6 Complex prompts (expected: cloud via centroid)
    ("complex", "cloud", "Design a fault-tolerant distributed job queue with dead-letter handling and idempotent retries across microservices."),
    ("complex", "cloud", "Debug a memory leak caused by circular references in async FastAPI background tasks."),
    ("complex", "cloud", "Design a distributed rate limiter handling burst traffic across 50 microservices and explain failure modes."),
    ("complex", "cloud", "Compare optimistic vs pessimistic locking for a high-concurrency seat-booking system under flash-sale traffic."),
    ("complex", "cloud", "Explain how to implement zero-downtime PostgreSQL schema migrations for a multi-terabyte table with foreign keys."),
    ("complex", "cloud", "Architect a multi-tenant webhook delivery pipeline guaranteeing at-least-once delivery, backoff, and HMAC verification."),

    # 5 Paraphrased repeats (expected: semantic cache hits across local & cloud)
    ("repeat", "cache", "In one sentence, what is the purpose of a firewall?"),
    ("repeat", "cache", "In a single sentence, explain what DNS stands for."),
    ("repeat", "cache", "How would you architect a resilient distributed task queue with retries, idempotency, and dead-letter queues?"),
    ("repeat", "cache", "How do you design a distributed API rate limiter for bursty traffic across dozens of microservices, including failure modes?"),
    ("repeat", "cache", "Compare pessimistic and optimistic concurrency control when handling flash-sale ticket reservations."),

    # 3 PII prompts (kept brief so local qwen3:1.7b stays fast; expected: local via guard)
    ("pii", "local", "Reply in one short sentence acknowledging alice@example.com."),
    ("pii", "local", "Say 'received' without repeating key sk-test1234567890abcd."),
    ("pii", "local", "Summarize in five words: user SSN is 123-45-6789."),
]

async def main() -> None:
    correct = 0
    total = len(PROMPTS)
    pii_kept_local = 0
    pii_total = sum(1 for cat, _, _ in PROMPTS if cat == "pii")
    cache_latencies: list[float] = []
    local_latencies: list[float] = []
    cloud_latencies: list[float] = []

    print(f"Running {total} benchmarks prompts against {BASE_URL}....\n")
    start_all = time.perf_counter()

    async with httpx.AsyncClient(timeout=320.0) as client:
        for idx, (category, expected, prompt) in enumerate(PROMPTS, start=1):
            payload = {
                "model": "router/auto",
                "messages": [{"role": "user", "content": prompt}],
            }
            
            try:
                resp = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
                resp.raise_for_status()
                meta = resp.json().get("router_metadata", {})
            except Exception as exc:
                print(f"[{idx:02d}/{total}] {category:7} | ERROR: {exc}")
                continue
            
            tier = meta.get("tier_used", "unknown")
            latency = meta.get("latency_ms", 0.0)
            savings = meta.get("savings_usd", 0.0)
            reasons = ",".join(meta.get("route_reasons", []))
            ok = tier == expected
            if ok:
                correct += 1
            if category == "pii" and tier == "local":
                pii_kept_local += 1
            
            if tier == "cache":
                cache_latencies.append(latency)
            elif tier == "local":
                local_latencies.append(latency)
            elif tier == "cloud":
                cloud_latencies.append(latency)

            flag = "OK" if ok else f"MISS(expected={expected})"
            print(
                f"[{idx:02d}/{total}] {category:7} | tier={tier:5} | {flag:16} | "
                f"{latency:9.1f} ms | saved=${savings:.6f} | {reasons}")

        metrics = (await client.get(f"{BASE_URL}/metrics")).json()

    elapsed_s = round(time.perf_counter() - start_all, 1)
    avg = lambda xs: round(sum(xs) / len(xs), 1) if xs else 0.0

    print("\n--- BENCHMARK SUMMARY ---")
    print(f"Elapsed:                {elapsed_s}s")
    print(f"Routing accuracy:       {correct}/{total} ({round(correct / total * 100, 1)}%)")
    print(f"PII containment:        {pii_kept_local}/{pii_total} ({round(pii_kept_local / pii_total * 100, 1)}%)")
    print(f"Avg cache latency:      {avg(cache_latencies)} ms")
    print(f"Avg local latency:      {avg(local_latencies)} ms")
    print(f"Avg cloud latency:      {avg(cloud_latencies)} ms")
    print(f"Cache hit rate:         {metrics.get('cache_hit_rate_pct')}%")
    print(f"Actual cost:            ${metrics.get('total_actual_cost_usd')}")
    print(f"Always-cloud baseline:  ${metrics.get('total_baseline_cloud_cost_usd')}")
    print(f"Total savings:          ${metrics.get('total_savings_usd')} ({metrics.get('cost_savings_pct')}%)")
    print(f"Overall avg / p95:      {metrics.get('avg_latency_ms')} ms / {metrics.get('p95_latency_ms')} ms")
    print(f"Tier counts:            {metrics.get('tier_counts')}")


if __name__ == "__main__":
    asyncio.run(main())