import httpx
from src.config import settings

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

async def call_cloud_model(messages: list[dict]) -> dict:
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": settings.cloud_model,
        "messages": messages,
        "stream": False
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            resp = await client.post(OPENAI_CHAT_URL, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise RuntimeError(f"OpenAI connection failed: {exc}") from exc
        
        if resp.status_code != 200:
            raise RuntimeError(f"OpenAI error {resp.status_code}: {resp.text}")
        
        return resp.json()