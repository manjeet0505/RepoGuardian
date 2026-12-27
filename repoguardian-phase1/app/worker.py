import logging
import os
import time

from celery import Celery

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "repoguardian",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)


@celery_app.task(
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,      # 2s, 4s, 8s exponential backoff
    retry_kwargs={"max_retries": 3},
)
def triage_incident_task(self, incident_log: str) -> dict:
    """Background task for heavy multi-agent incident triage."""
    logger.info("Starting async triage for task_id=%s", self.request.id)

    # Placeholder simulating LangGraph multi-agent triage (swap in your graph later)
    time.sleep(3)

    return {
        "task_id": self.request.id,
        "status": "completed",
        "input_preview": incident_log[:120],
        "root_cause": "Simulated async triage result (wire LangGraph here)",
    }