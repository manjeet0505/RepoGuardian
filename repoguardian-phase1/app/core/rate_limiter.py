import logging
import time
import uuid

from fastapi import HTTPException, Request, status

from app.core.cache import get_redis_client

logger = logging.getLogger(__name__)


async def enforce_rate_limit(
    request: Request,
    max_requests: int = 10,
    window_seconds: int = 60,
    scope: str = "global",
) -> None:
    """FastAPI dependency: Redis sliding-window rate limiter per client IP."""
    client_ip = request.client.host if request.client else "unknown"
    key = f"ratelimit:{scope}:{client_ip}"
    now = time.time()
    window_start = now - window_seconds
    member = f"{now}:{uuid.uuid4().hex}"

    try:
        client = get_redis_client()
        pipe = client.pipeline()
        pipe.zremrangebyscore(key, 0, window_start)
        pipe.zadd(key, {member: now})
        pipe.zcard(key)
        pipe.expire(key, window_seconds)
        _, _, request_count, _ = await pipe.execute()

        if request_count > max_requests:
            logger.warning("Rate limit exceeded for %s (count=%d)", key, request_count)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded: max {max_requests} requests per {window_seconds}s.",
                headers={"Retry-After": str(window_seconds)},
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Rate limiter Redis error (failing open): %s", exc)