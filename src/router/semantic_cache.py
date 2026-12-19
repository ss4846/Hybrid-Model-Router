import json
import struct
import uuid
import redis.asyncio as redis
from redis.exceptions import ResponseError

from src.config import settings

INDEX_NAME = "idx:semantic_cache"
KEY_PREFIX = "cache:"
EMBEDDING_DIM = 768
SIMILARITY_THRESHOLD = 0.80
CACHE_TTL_SECONDS = 3600

redis_client = redis.from_url(settings.redis_url, decode_responses=False)

def _vector_to_bytes(vector: list[float]) -> bytes:
    """Pack a list of Python floats into little-endian float32 binary bytes for Redis."""
    return struct.pack(f"<{len(vector)}f", *vector)

async def ensure_index_exists() -> None:
    #create redis index once and ignore if already exists
    try:
        await redis_client.execute_command(
            "FT.CREATE", INDEX_NAME,
            "ON", "HASH",
            "PREFIX", 1, KEY_PREFIX,
            "SCHEMA",
            "prompt", "TEXT",
            "response", "TEXT",
            "model", "TEXT",
            "vector", "VECTOR", "FLAT", "6",
            "TYPE", "FLOAT32",
            "DIM", str(EMBEDDING_DIM),
            "DISTANCE_METRIC", "COSINE",
        )
    except ResponseError as exc:
        if "Index already exists" not in str(exc):
            raise RuntimeError(exc) from exc
    

async def store_cached_response(
    prompt: str,
    embedding: list[float],
    response_data: dict,
    model_used: str
) -> None:
    key = f"{KEY_PREFIX}{uuid.uuid4().hex}"

    await redis_client.hset(key, mapping={
        "prompt": prompt,
        "response": json.dumps(response_data),
        "model": model_used,
        "vector": _vector_to_bytes(embedding)
    })

    await redis_client.expire(key, CACHE_TTL_SECONDS)


async def lookup_cached_response(
    embedding: list[float],
    threshold: float = SIMILARITY_THRESHOLD
) -> tuple[dict, float] | None:

    vec_bytes = _vector_to_bytes(embedding)

    result = await redis_client.execute_command(
        "FT.SEARCH", INDEX_NAME,
        "*=>[KNN 1 @vector $vec AS score]",
        "PARAMS", "2", "vec", vec_bytes,
        "SORTBY", "score",
        "RETURN", "4", "prompt", "response", "model", "score",
        "DIALECT", "2",
    )

    if not result or result[b'total_results'] == 0:
        return None  #cache is empty

    extra = result[b'results'][0][b'extra_attributes']

    similarity = round(1.0 - float(extra[b'score'].decode("utf-8")), 4)

    if similarity >= SIMILARITY_THRESHOLD:
        return (json.loads(extra[b'response'].decode("utf-8")), similarity)
    
    return None