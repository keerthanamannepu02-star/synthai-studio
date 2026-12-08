import os
import re
import uuid
from typing import List, Dict, Any
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from rank_bm25 import BM25Okapi
from ingest import DocumentChunk
import time

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

qdrant = QdrantClient(path="./qdrant_db")
COLLECTION_NAME = "research_sources"
EMBEDDING_MODEL = "gemini-embedding-001"
VECTOR_SIZE = 768


def init_collection():
    collections = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION_NAME not in collections:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def get_embedding(text: str) -> List[float]:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=VECTOR_SIZE),
    )
    return response.embeddings[0].values


def upsert_chunks(chunks: List[DocumentChunk]) -> int:
    init_collection()
    if not chunks:
        return 0

    # Safety cap for free-tier APIs so massive webpages don't hit 429 rate limits
    chunks_to_index = chunks[:60]
    points = []
    batch_size = 20

    for i in range(0, len(chunks_to_index), batch_size):
        batch = chunks_to_index[i : i + batch_size]
        texts = [c.text for c in batch]

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=VECTOR_SIZE),
        )

        for chunk, emb in zip(batch, response.embeddings):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=emb.values,
                    payload=chunk.model_dump(),
                )
            )

        if i + batch_size < len(chunks_to_index):
            time.sleep(1.5)  # Polite pause to respect free-tier per-minute limits

    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)

def hybrid_search_chunks(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    init_collection()

    # 1. Dense Vector Search via Qdrant
    query_vector = get_embedding(query)
    vector_hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k * 3,
    ).points

    # 2. Fetch all stored chunks for BM25 Lexical Scoring
    all_points, _ = qdrant.scroll(collection_name=COLLECTION_NAME, limit=1000, with_payload=True)
    if not all_points:
        return []

    corpus_payloads = [p.payload for p in all_points]
    tokenized_corpus = [tokenize(p["text"]) for p in corpus_payloads]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(tokenize(query))

    # Rank BM25 results descending
    bm25_ranked = sorted(
        zip(corpus_payloads, bm25_scores),
        key=lambda x: x[1],
        reverse=True,
    )[: top_k * 3]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_k = 60
    fused: Dict[str, Dict[str, Any]] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        cid = hit.payload["chunk_id"]
        fused[cid] = {
            **hit.payload,
            "vector_score": round(hit.score, 4),
            "bm25_score": 0.0,
            "rrf_score": 1.0 / (rrf_k + rank),
        }

    for rank, (payload, b_score) in enumerate(bm25_ranked, start=1):
        if b_score <= 0:
            continue
        cid = payload["chunk_id"]
        if cid not in fused:
            fused[cid] = {
                **payload,
                "vector_score": 0.0,
                "bm25_score": round(float(b_score), 2),
                "rrf_score": 0.0,
            }
        fused[cid]["bm25_score"] = round(float(b_score), 2)
        fused[cid]["rrf_score"] += 1.0 / (rrf_k + rank)

    # Sort by combined RRF score and normalize display score
    final_results = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]
    for item in final_results:
        item["score"] = item["vector_score"]  # Keep UI compatibility

    return final_results


def list_indexed_sources() -> List[Dict[str, Any]]:
    init_collection()
    all_points, _ = qdrant.scroll(collection_name=COLLECTION_NAME, limit=2000, with_payload=True)
    counts: Dict[str, int] = {}
    for p in all_points:
        name = p.payload.get("source_name", "Unknown")
        counts[name] = counts.get(name, 0) + 1
    return [{"name": k, "chunks": v} for k, v in counts.items()]


def delete_source(source_name: str):
    init_collection()
    qdrant.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(
            must=[FieldCondition(key="source_name", match=MatchValue(value=source_name))]
        ),
    )