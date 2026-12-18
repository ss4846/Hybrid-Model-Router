import time
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Hybrid Local-Cloud Model Router")

OLLAMA_BASE_URL = "http://localhost:11434"
LOCAL_MODEL = "qwen3:1.7b"

# --- 1. DATA SCHEMAS (Pydantic) ---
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
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            # response.raise_for_status()
            if response.status_code == 200:
                return {
                    "status": "ok",
                    "ollama": "connected"
                }
            else:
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

    #Decide which target model to call
    target_tier = "local"

    #Translate request into Ollama's payload format:
    payload = {"model": LOCAL_MODEL, "messages": [m.model_dump() for m in request.messages], "temperature": request.temperature, "stream": False}

    try: 
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{OLLAMA_BASE_URL}/v1/chat/completions", json=payload)
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)
            response_data = resp.json()

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        response_data["router_metadata"] = {"tier_used": target_tier, "model_used": LOCAL_MODEL, "latency_ms": latency_ms}

        return response_data

    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail=exc)