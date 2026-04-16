import math
from typing import List, Dict, Any, Optional
from datetime import datetime

class HybridRAGEngine:
    """
    The 'Gene' for the Hybrid-RAG-Temporal-Scorer solution.
    Coordinates Hybrid Search, Query Transformation, and Re-ranking.
    """
    def __init__(self, 
                 bm25_weight: float = 0.3, 
                 vector_weight: float = 0.7,
                 temporal_decay_lambda: float = 0.01):
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.temporal_decay_lambda = temporal_decay_lambda

    async def process_query(self, query: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        # 1. Query Transformation (HyDE)
        transformed_query = await self._apply_hyde(query)
        
        # 2. Retrieval (Hybrid Search)
        # In a real scenario, this calls MongoDB Atlas Search
        results = await self._hybrid_retrieve(transformed_query)
        
        # 3. Scoring & Re-ranking
        scored_results = self._apply_scoring(results)
        
        return {
            "original_query": query,
            "transformed_query": transformed_query,
            "results": scored_results
        }

    async def transform_query(self, query: str) -> str:
        """Public interface for query transformation (HyDE)."""
        return await self._apply_hyde(query)

    async def get_embedding(self, text: str) -> List[float]:
        """Public interface for generating embeddings."""
        # In a real implementation, this would call an embedding model
        # For now, return a dummy vector of size 128
        import random
        return [random.uniform(-1, 1) for _ in range(128)]

    async def _apply_hyde(self, query: str) -> str:
        """Simulate HyDE: Generate a hypothetical answer to improve vector search."""
        # Placeholder for LLM call to generate hypothetical doc
        return f"Hypothetical document based on: {query}"

    async def _hybrid_retrieve(self, query: str) -> List[Dict[str, Any]]:
        """Simulate MongoDB Atlas Search Hybrid Retrieval."""
        # Mocked data: [id, bm25_score, vector_score, timestamp]
        return [
            {"id": "doc_1", "bm25": 0.8, "vector": 0.9, "timestamp": "2026-04-15T10:00:00"},
            {"id": "doc_2", "bm25": 0.2, "vector": 0.95, "timestamp": "2024-01-01T00:00:00"}, # Outdated!
            {"id": "doc_3", "bm25": 0.5, "vector": 0.7, "timestamp": "2026-04-16T08:00:00"},
        ]

    def _apply_scoring(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Applies Hybrid Fusion + Temporal Decay."""
        import math
        scored = []
        now = datetime.now()

        for res in results:
            # Hybrid Score
            hybrid_score = (res['bm25'] * self.bm25_weight) + (res['vector'] * self.vector_weight)
            
            # Temporal Decay Score
            doc_time = datetime.fromisoformat(res['timestamp'])
            days_old = (now - doc_time).days
            # Formula: score * exp(-lambda * days)
            temporal_multiplier = math.exp(-self.temporal_decay_lambda * days_old)
            
            final_score = hybrid_score * temporal_multiplier
            
            res['final_score'] = float(final_score)
            res['temporal_multiplier'] = float(temporal_multiplier)
            scored.append(res)
            
        return sorted(scored, key=lambda x: x['final_score'], reverse=True)

if __name__ == "__main__":
    import asyncio
    engine = HybridRAGEngine()
    asyncio.run(engine.process_query("How to solve RAG hallucination?"))
