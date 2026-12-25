import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from redis.exceptions import RedisError

from src.config import settings
from src.providers.cloud_client import call_cloud_model
from src.providers.local_ollama import call_local_model
from src.router.classifier import centroid_router
from src.router.embeddings import get_embedding
from src.router.guards import run_guards
from src.router.telemetry import calculate_costs, log_request, summarize_metrics
from src.router.semantic_cache import (
    ensure_index_exists,
    lookup_cached_response,
    redis_client,
    store_cached_response,
)

#app lifespan (startup and shutdown hooks)
@asynccontextmanager
async def lifespan(app: FastAPI):
    #startup initialization (fail-open so the api still boots when a service is down)
    try:
        await ensure_index_exists()
    except RedisError as exc:
        print(f"[warn]Redis is down: {exc}")

    try:
        await centroid_router.initialize()
    except RuntimeError as exc:
        print(f"[warn]CentroidRouter initialization unsuccessful: {exc}")

    yield 
    await redis_client.aclose()

app = FastAPI(title="Hybrid Local-Cloud Model Router", lifespan=lifespan)

class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "router/auto"
    messages: list[Message]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = False


@app.get("/health")
async def health_check():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{settings.ollama_base_url}/api/tags")
            # response.raise_for_status()
            if response.status_code == 200:
                return {
                    "status": "ok",
                    "ollama": "connected"
                }
            return {
                "status": "degraded",
                "ollama": f"status_{response.status_code}"
            }
    except httpx.RequestError as exc:
        print("Failed to connect: ", exc)
        return {
            "status": "degraded",
            "ollama": "unreachable"
        }

@app.get("/metrics")
async def metrics():
    return summarize_metrics()

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    start_time = time.perf_counter()

    #convert Pydantic Message objects to plain dicts so guards and providers share them
    formatted_messages = [m.model_dump() for m in request.messages]

    guard_result = run_guards(formatted_messages)

    #split embedding eligibility from cache eligibility:
    #multi-turn auto chats still benifit from complexity routing and
    #only single-turn auto chats are safe to read/write in shared semantic cache
    needs_embedding = guard_result.force_tier is None and request.model == "router/auto"
    cache_eligible = needs_embedding and len(formatted_messages) == 1

    prompt_text = formatted_messages[-1]["content"]
    prompt_embedding: list[float] | None = None
    cached = None

    if needs_embedding:
        try:
            prompt_embedding = await get_embedding(prompt_text)
        except RuntimeError as exc:
            print(f"[warn] Embedding skipped: {exc}")
    
    #semantic cache lookup
    if cache_eligible and prompt_embedding is not None:
        try:
            cached = await lookup_cached_response(prompt_embedding)
        except RedisError as exc:
            print(f"[warn] Cache lookup skipped: {exc}")

        if cached is not None:                       #cache hit
            cached_response, similarity = cached
            latency_ms = round((time.perf_counter() - start_time)*1000, 2)
            cached_model = cached_response.get("model", "unknown")
            costs = calculate_costs("cache", cached_model, cached_response.get("usage") or {}, settings.cloud_model)
            metadata = {
                "tier_used": "cache",
                "model_used": cached_model,
                "cache_hit": True,
                "fallback_used": False,
                "similarity": similarity,
                "route_reasons": ["semantic_cache_hit"],
                "latency_ms": latency_ms,
                **costs
            }
            cached_response['router_metadata'] = metadata
            log_request(metadata)
            return cached_response
        

    if guard_result.force_tier == "local":
        target_tier = "local"
        model_used = settings.local_model
        route_reasons = guard_result.reasons
    
    elif guard_result.force_tier == "cloud":
        target_tier = "cloud"
        model_used = settings.cloud_model
        route_reasons = guard_result.reasons

    elif request.model == "router/cloud":
        target_tier = "cloud"
        model_used = settings.cloud_model
        route_reasons = ["caller_override: cloud"]       
    
    elif prompt_embedding is not None:
        try:
            classification = centroid_router.classify(prompt_embedding)
            target_tier = classification.tier
            model_used = settings.cloud_model if target_tier == "cloud" else settings.local_model
            route_reasons = [classification.reason]
        except RuntimeError as exc:
            print(f"[warn] Error occured: {exc}")
    
    else:
        target_tier = "local"
        model_used = settings.local_model
        route_reasons = ["default_local"]

    #dispatch to selected provider
    fallback_used = False
    try:
        if target_tier == "local":
            response_data = await call_local_model(formatted_messages, request.temperature)
        else:
            response_data = await call_cloud_model(formatted_messages)
            
    except RuntimeError as primary_exc:
        if guard_result.force_tier is not None:
            raise HTTPException(status_code=502, detail=str(primary_exc))
        
        fallback_tier = "local" if target_tier == "cloud" else "cloud"
        fallback_used = True
        route_reasons = [*route_reasons, f"fallback_from_{target_tier}"]
        print(f"[warn] {target_tier} failed {primary_exc}; failing over to {fallback_tier}")

        try:
            if fallback_tier == "cloud":
                response_data = await call_cloud_model(formatted_messages)
                model_used = settings.cloud_model
            else:
                response_data = await call_local_model(formatted_messages, temperature=request.temperature)
                model_used = settings.local_model
            target_tier = fallback_tier
        except RuntimeError as fallback_exc:
            raise HTTPException(
                status_code=502,
                detail=f"Primary ({target_tier}) and fallback ({fallback_tier}) failed: {fallback_exc}"
            )

    if cache_eligible and prompt_embedding is not None:
        try:
            await store_cached_response(prompt_text, prompt_embedding, response_data, model_used)
        except RedisError as exc:
            print(f"[warn] cache store failed: {exc}")
    
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    costs = calculate_costs(target_tier, model_used, response_data.get("usage") or {}, settings.cloud_model)

    metadata = {
        "tier_used": target_tier,
        "model_used": model_used,
        "cache_hit": False,
        "fallback_used": fallback_used,
        "route_reasons": route_reasons,
        "latency_ms": latency_ms,
        **costs,
    }

    response_data["router_metadata"] = metadata
    log_request(metadata)

    return response_data