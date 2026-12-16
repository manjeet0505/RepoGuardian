import shutil
import tempfile
from typing import Any
from qdrant_client.models import FieldCondition, Filter, Fusion, FusionQuery, MatchValue, Prefetch, SparseVector

from chunker import chunk_python_code, chunk_incident_logs
from rag_engine import RepoGuardianRAG


CORPUS = [
    # --- billing-api ---
    {
        "service_name": "billing-api",
        "file_path": "app/db/session.py",
        "content_type": "python",
        "content": (
            "from sqlalchemy import create_engine\n"
            "from sqlalchemy.orm import sessionmaker\n\n"
            "engine = create_engine('postgresql://user:pass@db:5432/billing', pool_size=5, max_overflow=10, pool_timeout=30)\n"
            "SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)\n\n"
            "def get_db():\n"
            "    db = SessionLocal()\n"
            "    try:\n"
            "        yield db\n"
            "    finally:\n"
            "        db.close()\n"
        ),
    },
    {
        "service_name": "billing-api",
        "file_path": "app/webhooks/stripe_handler.py",
        "content_type": "python",
        "content": (
            "import stripe\n"
            "from fastapi import HTTPException\n\n"
            "def verify_stripe_webhook(payload: bytes, sig_header: str, endpoint_secret: str):\n"
            "    try:\n"
            "        return stripe.Webhook.construct_event(payload, sig_header, endpoint_secret)\n"
            "    except stripe.error.SignatureVerificationError as exc:\n"
            "        raise HTTPException(status_code=400, detail='Invalid Stripe webhook signature') from exc\n"
        ),
    },
    {
        "service_name": "billing-api",
        "file_path": "app/services/invoice_calc.py",
        "content_type": "python",
        "content": (
            "from decimal import Decimal, ROUND_HALF_UP\n\n"
            "def compute_tax_total(subtotal: Decimal, gst_rate: Decimal) -> Decimal:\n"
            "    if subtotal < Decimal('0'):\n"
            "        raise ValueError('Subtotal cannot be negative')\n"
            "    tax = (subtotal * gst_rate).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
            "    return subtotal + tax\n"
        ),
    },
    {
        "service_name": "billing-api",
        "file_path": "logs/billing_incidents.log",
        "content_type": "log",
        "content": (
            "2026-12-10T09:14:22 ERROR [billing-api] stripe.error.SignatureVerificationError: "
            "No signatures found matching the expected signature for payload on /webhooks/stripe"
        ),
    },
    # --- auth-service ---
    {
        "service_name": "auth-service",
        "file_path": "app/security/jwt_manager.py",
        "content_type": "python",
        "content": (
            "import jwt\n"
            "from jwt import ExpiredSignatureError, InvalidTokenError\n\n"
            "def decode_access_token(token: str, secret_key: str) -> dict:\n"
            "    try:\n"
            "        return jwt.decode(token, secret_key, algorithms=['HS256'])\n"
            "    except ExpiredSignatureError:\n"
            "        raise PermissionError('Access token has expired; refresh required')\n"
            "    except InvalidTokenError as err:\n"
            "        raise PermissionError(f'Malformed JWT token: {err}')\n"
        ),
    },
    {
        "service_name": "auth-service",
        "file_path": "app/cache/rate_limiter.py",
        "content_type": "python",
        "content": (
            "import redis\n\n"
            "def check_login_rate_limit(r: redis.Redis, ip_addr: str, limit: int = 5) -> bool:\n"
            "    key = f'login_attempts:{ip_addr}'\n"
            "    count = r.incr(key)\n"
            "    if count == 1:\n"
            "        r.expire(key, 60)\n"
            "    return count <= limit\n"
        ),
    },
    {
        "service_name": "auth-service",
        "file_path": "app/models/user_repo.py",
        "content_type": "python",
        "content": (
            "from sqlalchemy.exc import IntegrityError\n\n"
            "def create_user_record(db, email: str, password_hash: str):\n"
            "    try:\n"
            "        db.execute('INSERT INTO users (email, password_hash) VALUES (:e, :p)', {'e': email, 'p': password_hash})\n"
            "        db.commit()\n"
            "    except IntegrityError:\n"
            "        db.rollback()\n"
            "        raise ValueError('Duplicate email address violates unique constraint users_email_key')\n"
        ),
    },
    # --- order-worker ---
    {
        "service_name": "order-worker",
        "file_path": "workers/inventory_lock.py",
        "content_type": "python",
        "content": (
            "import redis\n"
            "from redis.exceptions import LockError\n\n"
            "def reserve_sku_stock(r: redis.Redis, sku: str, qty: int):\n"
            "    lock = r.lock(f'lock:sku:{sku}', timeout=5, blocking_timeout=2)\n"
            "    if not lock.acquire():\n"
            "        raise LockError(f'Could not acquire distributed Redis lock for SKU {sku}')\n"
            "    try:\n"
            "        return True\n"
            "    finally:\n"
            "        lock.release()\n"
        ),
    },
    {
        "service_name": "order-worker",
        "file_path": "workers/celery_tasks.py",
        "content_type": "python",
        "content": (
            "from celery import shared_task\n"
            "from celery.exceptions import MaxRetriesExceededError\n\n"
            "@shared_task(bind=True, max_retries=3, default_retry_delay=10)\n"
            "def dispatch_shipment_webhook(self, order_id: str):\n"
            "    try:\n"
            "        return send_carrier_payload(order_id)\n"
            "    except ConnectionError as exc:\n"
            "        raise self.retry(exc=exc)\n"
        ),
    },
    {
        "service_name": "order-worker",
        "file_path": "workers/http_client.py",
        "content_type": "python",
        "content": (
            "import httpx\n\n"
            "async def fetch_carrier_rates(url: str, payload: dict) -> dict:\n"
            "    async with httpx.AsyncClient(timeout=3.0) as client:\n"
            "        resp = await client.post(url, json=payload)\n"
            "        resp.raise_for_status()\n"
            "        return resp.json()\n"
        ),
    },
]

GOLDEN_QUERIES = [
    # 12 Positive Queries
    {
        "query": "sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached, connection timed out, timeout 30.00",
        "service": "billing-api",
        "expected_file": "app/db/session.py",
    },
    {
        "query": "stripe.error.SignatureVerificationError: No signatures found matching the expected signature for payload",
        "service": "billing-api",
        "expected_file": "app/webhooks/stripe_handler.py",
    },
    {
        "query": "ValueError: Subtotal cannot be negative during GST invoice calculation",
        "service": "billing-api",
        "expected_file": "app/services/invoice_calc.py",
    },
    {
        "query": "Webhook signature failure incident on /webhooks/stripe endpoint",
        "service": "billing-api",
        "expected_file": "logs/billing_incidents.log",
    },
    {
        "query": "jwt.exceptions.ExpiredSignatureError: Signature has expired while decoding HS256 bearer token",
        "service": "auth-service",
        "expected_file": "app/security/jwt_manager.py",
    },
    {
        "query": "Redis incr login_attempts key failing to expire after 60 seconds brute force protection",
        "service": "auth-service",
        "expected_file": "app/cache/rate_limiter.py",
    },
    {
        "query": "psycopg2.errors.UniqueViolation: duplicate key value violates unique constraint users_email_key",
        "service": "auth-service",
        "expected_file": "app/models/user_repo.py",
    },
    {
        "query": "redis.exceptions.LockError: Unable to acquire distributed lock lock:sku:SKU-902 within blocking_timeout",
        "service": "order-worker",
        "expected_file": "workers/inventory_lock.py",
    },
    {
        "query": "celery.exceptions.MaxRetriesExceededError: Can't retry dispatch_shipment_webhook after 3 attempts",
        "service": "order-worker",
        "expected_file": "workers/celery_tasks.py",
    },
    {
        "query": "httpx.ReadTimeout: Carrier rate API request exceeded 3.0s timeout in fetch_carrier_rates",
        "service": "order-worker",
        "expected_file": "workers/http_client.py",
    },
    {
        "query": "Database session not closing properly in finally block causing connection exhaustion",
        "service": "billing-api",
        "expected_file": "app/db/session.py",
    },
    {
        "query": "Malformed JWT token raising InvalidTokenError in authentication middleware",
        "service": "auth-service",
        "expected_file": "app/security/jwt_manager.py",
    },
    # 3 Negative Queries (Should abstain -> expected_file = None)
    {
        "query": "Kubernetes CrashLoopBackOff OOMKilled exit code 137 in prometheus-node-exporter pod",
        "service": "billing-api",
        "expected_file": None,
    },
    {
        "query": "Kafka ConsumerGroupCoordinator rebalance timeout on topic clickstream-events",
        "service": "order-worker",
        "expected_file": None,
    },
    {
        "query": "Android Firebase Cloud Messaging APNs certificate expired push notification failure",
        "service": "auth-service",
        "expected_file": None,
    },
]


def retrieve_dense_only(rag: RepoGuardianRAG, query: str, service: str, top_k: int = 3) -> list[str]:
    dense_vec = next(rag.dense_model.query_embed(query)).tolist()
    hits = rag.client.query_points(
        collection_name=rag.collection_name,
        query=dense_vec,
        using="dense",
        query_filter=Filter(must=[FieldCondition(key="service_name", match=MatchValue(value=service))]),
        limit=top_k,
    ).points
    return [h.payload["file_path"] for h in hits]


def retrieve_hybrid_no_rerank(rag: RepoGuardianRAG, query: str, service: str, top_k: int = 3) -> list[str]:
    dense_vec = next(rag.dense_model.query_embed(query)).tolist()
    sparse_raw = next(rag.sparse_model.query_embed(query))
    sparse_vec = SparseVector(indices=sparse_raw.indices.tolist(), values=sparse_raw.values.tolist())
    hits = rag.client.query_points(
        collection_name=rag.collection_name,
        prefetch=[
            Prefetch(query=dense_vec, using="dense", limit=20),
            Prefetch(query=sparse_vec, using="sparse", limit=20),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        query_filter=Filter(must=[FieldCondition(key="service_name", match=MatchValue(value=service))]),
        limit=top_k,
    ).points
    return [h.payload["file_path"] for h in hits]


def evaluate_mode(name: str, ranked_results: list[tuple[list[str], str | None]]) -> dict[str, Any]:
    positives = [(preds, target) for preds, target in ranked_results if target is not None]
    negatives = [preds for preds, target in ranked_results if target is None]

    hits_at_3 = 0
    reciprocal_ranks = []

    for preds, target in positives:
        if target in preds[:3]:
            hits_at_3 += 1
            rank = preds[:3].index(target) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    abstained = sum(1 for preds in negatives if len(preds) == 0)

    return {
        "mode": name,
        "recall_at_3": round(hits_at_3 / len(positives), 4),
        "mrr": round(sum(reciprocal_ranks) / len(positives), 4),
        "negative_abstention": f"{abstained}/{len(negatives)}" if negatives else "N/A",
    }


def main() -> None:
    tmp_dir = tempfile.mkdtemp(prefix="repoguardian_eval_")
    rag = RepoGuardianRAG(persist_path=tmp_dir)

    try:
        total_chunks = 0
        for doc in CORPUS:
            if doc["content_type"] == "python":
                chunks = chunk_python_code(doc["content"], doc["service_name"], doc["file_path"])
            else:
                chunks = chunk_incident_logs(doc["content"], doc["service_name"], doc["file_path"])
            total_chunks += rag.ingest_chunks(chunks)

        print(f"Indexed {total_chunks} structure-aware chunks across {len(CORPUS)} files.\n")

        dense_runs = []
        hybrid_runs = []
        full_pipeline_runs = []

        for item in GOLDEN_QUERIES:
            q = item["query"]
            svc = item["service"]
            target = item["expected_file"]

            dense_preds = retrieve_dense_only(rag, q, svc, top_k=3)
            hybrid_preds = retrieve_hybrid_no_rerank(rag, q, svc, top_k=3)
            reranked_hits = rag.retrieve(q, top_k=3, service_filter=svc, min_rerank_score=-3.0)
            reranked_preds = [h["file_path"] for h in reranked_hits]

            dense_runs.append((dense_preds, target))
            hybrid_runs.append((hybrid_preds, target))
            full_pipeline_runs.append((reranked_preds, target))

        summary = [
            evaluate_mode("1. Dense Only (MiniLM)", dense_runs),
            evaluate_mode("2. Hybrid RRF (Dense + BM25)", hybrid_runs),
            evaluate_mode("3. Hybrid RRF + Cross-Encoder", full_pipeline_runs),
        ]

        print(f"{'Retrieval Pipeline':<34} | {'Recall@3':<10} | {'MRR':<10} | {'Abstention (Neg)'}")
        print("-" * 78)
        for row in summary:
            print(
                f"{row['mode']:<34} | {row['recall_at_3']:<10.4f} | {row['mrr']:<10.4f} | {row['negative_abstention']}"
            )
    finally:
        rag.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()