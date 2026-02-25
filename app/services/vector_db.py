"""
EVOCA — Vector Database Service (IrisDB / ChromaDB)

Abstraction layer that works with both:
  - IrisDB (production)  — InterSystems IRIS vector store
  - ChromaDB (dev/test)  — local persistent vector store

The vector DB stores embeddings for:
  1. Memory combined_text  → collection: "memories"
  2. Person bio + interactions → collection: "people"
  3. User profile summary → collection: "profiles"

All queries use cosine similarity to retrieve the most relevant
chunks for the chatbot's RAG (Retrieval-Augmented Generation) pipeline.
"""
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
import structlog

from app.core.config import settings

log = structlog.get_logger(__name__)


# ════════════════════════════════════════════════════════════
#  ABSTRACT INTERFACE
# ════════════════════════════════════════════════════════════
class VectorDBClient(ABC):

    @abstractmethod
    async def upsert(
        self,
        collection: str,
        doc_id: str,
        embedding: List[float],
        metadata: Dict[str, Any],
        text: str,
    ) -> str:
        """Store or update a document with its embedding."""

    @abstractmethod
    async def query(
        self,
        collection: str,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        """Return top-n most similar documents."""

    @abstractmethod
    async def delete(self, collection: str, doc_id: str) -> bool:
        """Remove a document from the collection."""

    @abstractmethod
    async def get(self, collection: str, doc_id: str) -> Optional[Dict]:
        """Fetch a specific document by ID."""


# ════════════════════════════════════════════════════════════
#  CHROMADB IMPLEMENTATION (dev / local)
# ════════════════════════════════════════════════════════════
class ChromaVectorDB(VectorDBClient):
    """
    Uses ChromaDB for local development.
    Data is persisted in CHROMA_PERSIST_DIR.
    """
    def __init__(self):
        try:
            import chromadb
            self._client = chromadb.PersistentClient(
                path=settings.CHROMA_PERSIST_DIR
            )
            log.info("chromadb_connected", path=settings.CHROMA_PERSIST_DIR)
        except ImportError:
            raise RuntimeError(
                "chromadb not installed. Run: pip install chromadb"
            )

    def _collection(self, name: str):
        return self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    async def upsert(
        self,
        collection: str,
        doc_id: str,
        embedding: List[float],
        metadata: Dict[str, Any],
        text: str,
    ) -> str:
        col = self._collection(collection)
        # Sanitize metadata (ChromaDB only allows str/int/float/bool)
        clean_meta = {
            k: str(v) if not isinstance(v, (str, int, float, bool)) else v
            for k, v in metadata.items()
            if v is not None
        }
        col.upsert(
            ids=[doc_id],
            embeddings=[embedding],
            metadatas=[clean_meta],
            documents=[text],
        )
        log.debug("vector_upserted", collection=collection, doc_id=doc_id)
        return doc_id

    async def query(
        self,
        collection: str,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        col = self._collection(collection)
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, col.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = col.query(**kwargs)
        output = []
        if not results["ids"] or not results["ids"][0]:
            return output

        for i, doc_id in enumerate(results["ids"][0]):
            output.append({
                "id": doc_id,
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i],  # cosine → similarity
            })
        return output

    async def delete(self, collection: str, doc_id: str) -> bool:
        col = self._collection(collection)
        col.delete(ids=[doc_id])
        return True

    async def get(self, collection: str, doc_id: str) -> Optional[Dict]:
        col = self._collection(collection)
        result = col.get(ids=[doc_id], include=["documents", "metadatas"])
        if not result["ids"]:
            return None
        return {
            "id": result["ids"][0],
            "text": result["documents"][0],
            "metadata": result["metadatas"][0],
        }


# ════════════════════════════════════════════════════════════
#  IRISDB IMPLEMENTATION (production)
# ════════════════════════════════════════════════════════════
class IrisVectorDB(VectorDBClient):
    """
    Uses InterSystems IRIS for production vector storage.
    IRIS supports native vector similarity search via SQL.

    Assumes tables like:
      CREATE TABLE evoca_vectors (
        id VARCHAR(36) PRIMARY KEY,
        collection VARCHAR(100),
        embedding VECTOR(1536),
        text LONGVARCHAR,
        metadata LONGVARCHAR,
        user_id VARCHAR(36),
        created_at DATETIME
      );
    """
    def __init__(self):
        try:
            import iris  # InterSystems IRIS Python driver
            self._conn = iris.connect(
                f"{settings.IRIS_HOST}:{settings.IRIS_PORT}/{settings.IRIS_NAMESPACE}",
                settings.IRIS_USERNAME,
                settings.IRIS_PASSWORD,
            )
            log.info("iris_connected", host=settings.IRIS_HOST)
        except ImportError:
            raise RuntimeError(
                "iris driver not installed. See: "
                "https://github.com/intersystems-community/iris-python-wheel"
            )

    async def upsert(self, collection, doc_id, embedding, metadata, text) -> str:
        import json
        cursor = self._conn.cursor()
        embedding_str = str(embedding)  # IRIS VECTOR format: [0.1, 0.2, ...]
        meta_str = json.dumps(metadata)
        cursor.execute(
            """
            INSERT OR REPLACE INTO evoca_vectors
              (id, collection, embedding, text, metadata, user_id, created_at)
            VALUES (?, ?, TO_VECTOR(?), ?, ?, ?, NOW())
            """,
            [doc_id, collection, embedding_str, text, meta_str,
             metadata.get("user_id", "")]
        )
        self._conn.commit()
        return doc_id

    async def query(self, collection, query_embedding, n_results=5, where=None):
        import json
        cursor = self._conn.cursor()
        q_str = str(query_embedding)
        where_clause = f"AND collection = '{collection}'"
        if where and "user_id" in where:
            where_clause += f" AND user_id = '{where['user_id']}'"
        cursor.execute(
            f"""
            SELECT TOP {n_results}
              id, text, metadata,
              VECTOR_DOT_PRODUCT(embedding, TO_VECTOR(?)) AS score
            FROM evoca_vectors
            WHERE collection = ? {where_clause}
            ORDER BY score DESC
            """,
            [q_str, collection]
        )
        rows = cursor.fetchall()
        return [
            {
                "id": r[0],
                "text": r[1],
                "metadata": json.loads(r[2]) if r[2] else {},
                "score": float(r[3]),
            }
            for r in rows
        ]

    async def delete(self, collection, doc_id) -> bool:
        cursor = self._conn.cursor()
        cursor.execute(
            "DELETE FROM evoca_vectors WHERE id = ? AND collection = ?",
            [doc_id, collection]
        )
        self._conn.commit()
        return True

    async def get(self, collection, doc_id) -> Optional[Dict]:
        import json
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT id, text, metadata FROM evoca_vectors WHERE id = ? AND collection = ?",
            [doc_id, collection]
        )
        row = cursor.fetchone()
        if not row:
            return None
        return {"id": row[0], "text": row[1], "metadata": json.loads(row[2] or "{}")}


# ════════════════════════════════════════════════════════════
#  FACTORY
# ════════════════════════════════════════════════════════════
_vector_client: Optional[VectorDBClient] = None


def get_vector_db() -> VectorDBClient:
    """
    Singleton factory. Returns the configured VectorDB client.
    Called as a FastAPI dependency or directly from services.
    """
    global _vector_client
    if _vector_client is None:
        if settings.VECTOR_DB_BACKEND == "iris":
            _vector_client = IrisVectorDB()
        else:
            _vector_client = ChromaVectorDB()
        log.info("vector_db_initialized", backend=settings.VECTOR_DB_BACKEND)
    return _vector_client


# ════════════════════════════════════════════════════════════
#  HIGH-LEVEL HELPERS (used by services)
# ════════════════════════════════════════════════════════════
COLLECTIONS = {
    "memories":  "evoca_memories",
    "people":    "evoca_people",
    "profiles":  "evoca_profiles",
}


async def store_memory_vector(
    memory_id: str,
    user_id: str,
    combined_text: str,
    embedding: List[float],
    extra_metadata: Dict = {},
) -> str:
    db = get_vector_db()
    return await db.upsert(
        collection=COLLECTIONS["memories"],
        doc_id=memory_id,
        embedding=embedding,
        metadata={"user_id": user_id, "type": "memory", **extra_metadata},
        text=combined_text,
    )


async def store_person_vector(
    person_id: str,
    user_id: str,
    person_text: str,
    embedding: List[float],
) -> str:
    db = get_vector_db()
    return await db.upsert(
        collection=COLLECTIONS["people"],
        doc_id=person_id,
        embedding=embedding,
        metadata={"user_id": user_id, "type": "person"},
        text=person_text,
    )


async def search_memories(
    user_id: str,
    query_embedding: List[float],
    n_results: int = 5,
) -> List[Dict]:
    db = get_vector_db()
    return await db.query(
        collection=COLLECTIONS["memories"],
        query_embedding=query_embedding,
        n_results=n_results,
        where={"user_id": user_id},
    )


async def search_people(
    user_id: str,
    query_embedding: List[float],
    n_results: int = 3,
) -> List[Dict]:
    db = get_vector_db()
    return await db.query(
        collection=COLLECTIONS["people"],
        query_embedding=query_embedding,
        n_results=n_results,
        where={"user_id": user_id},
    )
