from rag_engine import RepoGuardianRAG

rag = RepoGuardianRAG(persist_path="./qdrant_test_db")

sample_chunks = [
    {
        "text": "sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached, connection timed out, timeout 30.00",
        "service_name": "billing-api",
        "file_path": "app/db/session.py",
        "chunk_type": "incident_log",
    },
    {
        "text": "def get_db(): db = SessionLocal(); try: yield db finally: db.close()",
        "service_name": "billing-api",
        "file_path": "app/db/session.py",
        "chunk_type": "code",
    },
    {
        "text": "RedisConnectionError: Error 111 connecting to redis:6379. Connection refused.",
        "service_name": "auth-service",
        "file_path": "app/cache/redis_client.py",
        "chunk_type": "incident_log",
    },
    {
        "text": "async def verify_jwt_token(token: str): return jwt.decode(token, SECRET_KEY, algorithms=['HS256'])",
        "service_name": "auth-service",
        "file_path": "app/core/security.py",
        "chunk_type": "code",
    },
]

count = rag.ingest_chunks(sample_chunks)
print(f"Ingested {count} chunks.")

results = rag.retrieve(
    query="Why is QueuePool timing out in billing?",
    top_k=2,
    service_filter="billing-api",
)

for rank, res in enumerate(results, start=1):
    print(f"\n--- Rank {rank} (RRF: {res['rrf_score']} | Rerank: {res['rerank_score']}) ---")
    print(f"[{res['service_name']} | {res['file_path']}] {res['text']}")