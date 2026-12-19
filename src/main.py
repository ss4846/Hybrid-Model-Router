import time
from contextlib import asynccontextmanager
from redis.exceptions import RedisError

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import settings
from src.providers.cloud_client import call_cloud_model
from src.providers.local_ollama import call_local_model
from src.router.embeddings import get_embedding
from src.router.guards import run_guards
from src.router.semantic_cache import (
    ensure_index_exists,
    lookup_cached_response,
    redis_client,
    store_cached_response,
)

#app lifespan (startup and shutdown hooks)
@asynccontextmanager
async def lifespan(app: FastAPI):
    await ensure_index_exists()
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


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    start_time = time.perf_counter()

    #convert Pydantic Message objects to plain dicts so guards and providers share them
    formatted_messages = [m.model_dump() for m in request.messages]

    guard_result = run_guards(formatted_messages)

    #only cache when no guard fired(no pii/oversized), called used router/auto and it's a single turn prompt
    cache_eligible = (
        guard_result.force_tier is None
        and request.model == "router/auto"
        and len(formatted_messages) == 1
    )

    prompt_text = formatted_messages[-1]["content"]
    prompt_embedding: list[float] | None = None

    if cache_eligible:
        try:
            prompt_embedding = await get_embedding(prompt_text)
        except RuntimeError as exc:
            print(f"[warn] Embedding skipped: {exc}")

        if prompt_embedding is not None:
            try:
                cached = await lookup_cached_response(prompt_embedding)
            except RedisError as exc:
                print(f"[warn] Cache lookup skipped: {exc}")

        if cached is not None:                       #cache hit
            cached_response, similarity = cached
            latency_ms = round((time.perf_counter() - start_time)*1000, 2)
            cached_response['router_metadata'] = {
                "tier_used": "cache",
                "model_used": cached_response.get("model", "unknown"),
                "cache_hit": True,
                "similarity": similarity,
                "route_reasons": ["semantic_cache_hit"],
                "latency_ms": latency_ms
            }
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
    
    else:
        target_tier = "local"
        model_used = settings.local_model
        route_reasons = ["default_local"]

    #dispatch to selected provider
    try:
        if target_tier == "local":
            response_data = await call_local_model(formatted_messages, request.temperature)
        else:
            response_data = await call_cloud_model(formatted_messages)
            
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    if cache_eligible and prompt_embedding is not None:
        try:
            await store_cached_response(prompt_text, prompt_embedding, response_data, model_used)
        except RedisError as exc:
            print(f"[warn] cache store failed: {exc}")
    
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    response_data["router_metadata"] = {
        "tier_used": target_tier,
        "model_used": model_used,
        "cache_hit": False,
        "route_reasons": route_reasons,
        "latency_ms": latency_ms
    }

    return response_data