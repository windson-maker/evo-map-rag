import asyncio
import numpy as np
from datetime import datetime, timedelta

# In-line implementation for the test to avoid import errors in this environment
class MockHybridRAGEngine:
    def __init__(self, bm25_weight=0.3, vector_weight=0.7, temporal_decay_lambda=0.01):
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.temporal_decay_lambda = temporal_decay_lambda

async def run_validation():
    engine = MockHybridRAGEngine(bm25_weight=0.3, vector_weight=0.7, temporal_decay_lambda=0.01)
    now = datetime.now()
    
    test_docs = [
        {
            "id": "OLD_HIGH_SEMANTIC",
            "bm25": 0.9, 
            "vector": 0.98, 
            "timestamp": (now - timedelta(days=730)).isoformat(),
            "desc": "极高语义匹配，但已过期"
        },
        {
            "id": "NEW_MID_SEMANTIC",
            "bm25": 0.5, 
            "vector": 0.75, 
            "timestamp": now.isoformat(),
            "desc": "中等语义匹配，且非常新"
        },
        {
            "id": "NEW_LOW_SEMANTIC",
            "bm25": 0.2, 
            "vector": 0.3, 
            "timestamp": now.isoformat(),
            "desc": "低语义匹配，但很新"
        }
    ]

    print(f"--- 🚀 EvoMap RAG 验证测试 ---")
    print(f"当前时间: {now.isoformat()}\n")
    print(f"{'ID':<20} | {'Hybrid':<8} | {'Decay':<8} | {'Final':<8} | {'Status'}")
    print("-" * 70)

    results = []
    for doc in test_docs:
        hybrid_score = (doc['bm25'] * engine.bm25_weight) + (doc['vector'] * engine.vector_weight)
        doc_time = datetime.fromisoformat(doc['timestamp'])
        days_old = (now - doc_time).days
        
        temporal_multiplier = np.exp(-engine.temporal_decay_lambda * days_old)
        final_score = hybrid_score * temporal_multiplier
        
        results.append({
            **doc,
            "hybrid": hybrid_score,
            "decay": temporal_multiplier,
            "final": final_score
        })

    results.sort(key=lambda x: x['final'], reverse=True)

    for r in results:
        print(f"{r['id']:<20} | {r['hybrid']:<8.3f} | {r['decay']:<8.3f} | {r['final']:<8.3f} | {r['desc']}")

if __name__ == "__main__":
    asyncio.run(run_validation())
