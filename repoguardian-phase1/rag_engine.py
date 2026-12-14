import uuid
from typing import Any
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    Modifier,
    PointStruct,
    Prefetch,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)


class RepoGuardianRAG:
    def __init__(
        self,
        collection_name: str = "repoguardian_context",
        persist_path: str = "./qdrant_data",
    ) -> None:
        self.collection_name = collection_name
        # Local persistent Qdrant storage (zero Docker/cloud setup required)
        self.client = QdrantClient(path=persist_path)

        # Initialize local ONNX models via FastEmbed
        self.dense_model = TextEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
        self.reranker = TextCrossEncoder(
            model_name="Xenova/ms-marco-MiniLM-L-6-v2"
        )

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create collection with named Dense + Sparse (BM25 + IDF) spaces and payload index."""
        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": VectorParams(
                    size=384,
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(on_disk=False),
                    modifier=Modifier.IDF,
                )
            },
        )

        # In-graph filter index for fast metadata filtering
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="service_name",
            field_schema="keyword",
        )

    @staticmethod
    def _build_point_id(chunk: dict[str, Any], index: int) -> str:
        """Generate a deterministic UUIDv5 so re-ingesting identical chunks overwrites instead of duplicating."""
        unique_key = (
            f"{chunk.get('service_name', 'unknown')}:"
            f"{chunk.get('file_path', 'unknown')}:"
            f"{index}:"
            f"{chunk['text'].strip()}"
        )
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_key))

    def ingest_chunks(self, chunks: list[dict[str, Any]]) -> int:
        """
        Embed and upsert code/log chunks into Qdrant using deterministic UUIDs.
        Each chunk dict expects: {"text": str, "service_name": str, "file_path": str, "chunk_type": str}
        """
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        dense_embeddings = list(self.dense_model.embed(texts))
        sparse_embeddings = list(self.sparse_model.embed(texts))

        points: list[PointStruct] = []
        for idx, chunk in enumerate(chunks):
            sparse_vec = sparse_embeddings[idx]
            points.append(
                PointStruct(
                    id=self._build_point_id(chunk, idx),
                    vector={
                        "dense": dense_embeddings[idx].tolist(),
                        "sparse": SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "text": chunk["text"],
                        "service_name": chunk.get("service_name", "unknown"),
                        "file_path": chunk.get("file_path", "unknown"),
                        "chunk_type": chunk.get("chunk_type", "code"),
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        return len(points)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        service_filter: str | None = None,
        prefetch_limit: int = 20,
        min_rerank_score: float = -3.0,
    ) -> list[dict[str, Any]]:
        """
        Two-stage retrieval with score thresholding:
        1. Hybrid Search (Dense + BM25 Sparse) via parallel Prefetch + Server-side RRF
        2. Cross-Encoder Reranking + cutoff to drop low-confidence noise
        """
        dense_query = next(self.dense_model.query_embed(query)).tolist()
        sparse_raw = next(self.sparse_model.query_embed(query))
        sparse_query = SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )

        query_filter = None
        if service_filter:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="service_name",
                        match=MatchValue(value=service_filter),
                    )
                ]
            )

        # Stage 1: Parallel Prefetch + Server-Side RRF Fusion
        hybrid_hits = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                Prefetch(
                    query=dense_query,
                    using="dense",
                    limit=prefetch_limit,
                ),
                Prefetch(
                    query=sparse_query,
                    using="sparse",
                    limit=prefetch_limit,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            query_filter=query_filter,
            limit=max(top_k * 3, 10),
        ).points

        if not hybrid_hits:
            return []

        candidate_docs = [hit.payload["text"] for hit in hybrid_hits]

        # Stage 2: Cross-Encoder Reranking + Relevance Cutoff
        rerank_scores = list(self.reranker.rerank(query, candidate_docs))
        scored_candidates = sorted(
            zip(hybrid_hits, rerank_scores),
            key=lambda pair: pair[1],
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for hit, rerank_score in scored_candidates:
            score_val = float(rerank_score)
            if score_val < min_rerank_score:
                continue

            results.append(
                {
                    "text": hit.payload["text"],
                    "service_name": hit.payload["service_name"],
                    "file_path": hit.payload["file_path"],
                    "chunk_type": hit.payload["chunk_type"],
                    "rrf_score": round(hit.score, 4),
                    "rerank_score": round(score_val, 4),
                }
            )
            if len(results) >= top_k:
                break

        return results

    def close(self) -> None: 
        """Explicitly release Qdrant local storage lock on shutdown."""
        self.client.close()