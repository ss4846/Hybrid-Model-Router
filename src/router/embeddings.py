import math
import httpx
from src.config import settings

async def get_embedding(text: str) -> list[float]:
    payload = {
        "model": settings.embedding_model,
        "input": text
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(f"{settings.ollama_base_url}/api/embed", json=payload)
        except httpx.RequestError as exc:
            raise RuntimeError(f"Ollama embedding failed: {exc}") from exc

    if response.status_code != 200:
        raise RuntimeError(f"Ollama embedding error {response.status_code}: {response.text}")
    
    data = response.json()

    return data['embeddings'][0]

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))

    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0

    return dot_product / (norm_a * norm_b)