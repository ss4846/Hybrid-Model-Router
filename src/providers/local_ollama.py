import httpx
from src.config import settings

async def call_local_model(messages: list[dict], temperature: float = 0.7) -> dict:
    payload = {
        "model": settings.local_model,
        "messages": messages,
        "temperature": temperature,
        "stream": False
    }

    timeout = httpx.Timeout(300.0, connect=5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            resp = await client.post(f"{settings.ollama_base_url}/v1/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise RuntimeError(f"Ollama timed out ({type(exc).__name__}): {exc!r}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Ollama connection failed: ({type(exc).__name__}): {exc!r}") from exc
        
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama error {resp.status_code}: {resp.text}")
        
        return resp.json()
