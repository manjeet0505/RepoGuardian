import hashlib
import json
import logging
import os
from typing import Any, Optional

import redis.asyncio as redis

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DEFAULT_TTL_SECONDS = 3600  # 1 hour

_redis_client: Optional[redis.Redis] = None


def get_redis_client() -> redis.Redis:
    """Lazy-initialize a shared async Redis client."""
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.from_url(REDIS_URL, decode_responses=True)
    return _redis_client


def make_cache_key(prefix: str, payload: str) -> str:
    """Create a deterministic SHA-256 cache key (e.g., cache:triage:<hash>)."""
    normalized = payload.strip().lower()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"cache:{prefix}:{digest}"


async def get_cached_response(prefix: str, payload: str) -> Optional[dict[str, Any]]:
    """Return cached JSON dict on hit, or None on miss / Redis error."""
    key = make_cache_key(prefix, payload)
    try:
        client = get_redis_client()
        raw = await client.get(key)
        if raw:
            logger.info("Redis CACHE HIT: %s", key)
            return json.loads(raw)
        logger.info("Redis CACHE MISS: %s", key)
        return None
    except Exception as exc:
        logger.warning("Redis GET failed (failing open): %s", exc)
        return None


async def set_cached_response(
    prefix: str,
    payload: str,
    value: dict[str, Any],
    ttl: int = DEFAULT_TTL_SECONDS,
) -> None:
    """Store JSON response in Redis with a TTL."""
    key = make_cache_key(prefix, payload)
    try:
        client = get_redis_client()
        await client.setex(key, ttl, json.dumps(value))
        logger.info("Redis CACHE SET: %s (ttl=%ss)", key, ttl)
    except Exception as exc:
        logger.warning("Redis SET failed (ignoring): %s", exc)
        