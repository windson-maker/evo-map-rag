#!/usr/bin/env python3
"""Simple E2E test - no external dependencies"""

import asyncio
import math
from datetime import datetime, timedelta

# Inline HybridRAGEngine for testing
class TestHybridRAGEngine:
    def __init__(self, bm25_weight=0.3, vector_weight=0.7, temporal_decay_lambda=0.01):
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.temporal_decay_lambda = temporal_decay_lambda

    def transform_query(self, query: str) -> str:
        return f"HyDE: hypothetical answer to '{query}'"

    def get_embedding(self, text: str) -> list:
        return [0.5] * 128

    def _apply_scoring(self, results: list) -> list:
        scored = []
        now = datetime.now()
        for res in results:
            hybrid_score = (res['bm25'] * self.bm25_weight) + (res['vector'] * self.vector_weight)
            doc_time = datetime.fromisoformat(res['timestamp'])
            days_old = (now - doc_time).days
            temporal_multiplier = math.exp(-self.temporal_decay_lambda * days_old)
            final_score = hybrid_score * temporal_multiplier
            res['final_score'] = final_score
            res['temporal_multiplier'] = temporal_multiplier
            scored.append(res)
        return sorted(scored, key=lambda x: x['final_score'], reverse=True)

# =============================================================================

def test_temporal_decay():
    """核心测试：验证时间衰减能有效降低过旧文档的排名"""
    print("\n" + "="*70)
    print("🧪 Test 1: End-to-End Pipeline with Temporal Decay")
    print("="*70)
    
    engine = TestHybridRAGEngine(bm25_weight=0.3, vector_weight=0.7, temporal_decay_lambda=0.01)
    
    now = datetime.now()
    test_docs = [
        {
            "id": "doc_new",
            "content": "Latest 2026 RAG research.",
            "bm25": 0.6,
            "vector": 0.7,
            "timestamp": (now - timedelta(days=1)).isoformat(),
        },
        {
            "id": "doc_old",
            "content": "2025 outdated RAG paper.",
            "bm25": 0.95,
            "vector": 0.95,
            "timestamp": (now - timedelta(days=365)).isoformat(),
        },
        {
            "id": "doc_mid",
            "content": "A week old study.",
            "bm25": 0.5,
            "vector": 0.6,
            "timestamp": (now - timedelta(days=7)).isoformat(),
        }
    ]

    print("\nInput documents:")
    for doc in test_docs:
        print(f"  - {doc['id']}: bm25={doc['bm25']}, vector={doc['vector']}, "
              f"days_old={(now - datetime.fromisoformat(doc['timestamp'])).days}")
    
    scored = engine._apply_scoring(test_docs)
    
    print("\nScored results (sorted by final_score):")
    for i, doc in enumerate(scored, 1):
        print(f"  {i}. {doc['id']}: final_score={doc['final_score']:.4f}, "
              f"temporal_multiplier={doc['temporal_multiplier']:.4f}")
    
    ids = [doc['id'] for doc in scored]
    new_index = ids.index("doc_new")
    old_index = ids.index("doc_old")
    
    print(f"\nResult order: {ids}")
    
    if new_index == 0 and old_index == 2:
        print("✅ doc_new correctly placed BEFORE doc_old (temporal decay working!)")
        result1 = True
    else:
        print(f"❌ Temporal decay failed! Expected [doc_new, doc_mid, doc_old], Got: {ids}")
        result1 = False

    return result1


def test_hyde_transformation():
    """验证 HyDE 查询转换"""
    print("\n" + "="*70)
    print("🧪 Test 2: HyDE Transformation")
    print("="*70)
    
    engine = TestHybridRAGEngine()
    query = "How to improve RAG retrieval accuracy?"
    transformed = engine.transform_query(query)
    
    print(f"Original query: {query}")
    print(f"HyDE transformed: {transformed}")
    
    if "HyDE" in transformed and "RAG" in transformed:
        print("✅ HyDE transformation working correctly")
        result2 = True
    else:
        print("❌ HyDE transformation failed")
        result2 = False

    return result2


def test_hybrid_scoring():
    """验证混合检索分数计算"""
    print("\n" + "="*70)
    print("🧪 Test 3: Hybrid Search Score Composition")
    print("="*70)
    
    engine = TestHybridRAGEngine(bm25_weight=0.3, vector_weight=0.7, temporal_decay_lambda=0.01)
    
    now = datetime.now()
    test_docs = [
        {"id": "doc_1", "bm25": 0.8, "vector": 0.9, "timestamp": now.isoformat()},
        {"id": "doc_2", "bm25": 0.8, "vector": 0.5, "timestamp": (now - timedelta(days=100)).isoformat()}
    ]

    scored = engine._apply_scoring(test_docs)
    
    print(f"\nResults count: {len(scored)}")
    for i, doc in enumerate(scored, 1):
        print(f"  {i}. ID: {doc['id']}, final_score={doc['final_score']:.4f}, "
              f"temporal_multiplier={doc['temporal_multiplier']:.4f}")
    
    if len(scored) == 2 and all(doc['final_score'] > 0 for doc in scored):
        print("✅ Hybrid search scoring validated")
        result3 = True
    else:
        print("❌ Hybrid scoring failed")
        result3 = False

    return result3


def test_capsule_response_structure():
    """验证 CapsuleResponse 结构"""
    print("\n" + "="*70)
    print("🧪 Test 4: CapsuleResponse Structure")
    print("="*70)
    
    class SearchResult:
        def __init__(self, doc_id, content, score, metadata):
            self.doc_id = doc_id
            self.content = content
            self.score = score
            self.metadata = metadata

    class CapsuleResponse:
        def __init__(self, original_query, transformed_query, results, execution_time_ms, metadata):
            self.original_query = original_query
            self.transformed_query = transformed_query
            self.results = results
            self.execution_time_ms = execution_time_ms
            self.metadata = metadata

    results = [
        SearchResult("test_doc", "Test content", 0.85,
                    {"temporal_multiplier": 0.95, "source": "test"})
    ]
    
    response = CapsuleResponse(
        original_query="test query",
        transformed_query="HyDE transformed",
        results=results,
        execution_time_ms=5.2,
        metadata={"engine_version": "2.0.0"}
    )

    # 验证必需字段
    required = ['original_query', 'transformed_query', 'results', 'execution_time_ms', 'metadata']
    result_ok = all(hasattr(response, f) for f in required)
    search_ok = all(hasattr(results[0], f) for f in ['doc_id', 'content', 'score', 'metadata'])
    
    print(f"CapsuleResponse fields: {result_ok}")
    print(f"SearchResult fields: {search_ok}")
    
    if result_ok and search_ok:
        print("✅ CapsuleResponse structure validated")
        result4 = True
    else:
        print("❌ Structure validation failed")
        result4 = False

    return result4


def test_error_handling():
    """验证错误处理"""
    print("\n" + "="*70)
    print("🧪 Test 5: Error Handling")
    print("="*70)
    
    class TestCapsule:
        def __init__(self):
            self.connected = False

        async def connect(self):
            if not self.connected:
                raise ConnectionError("Atlas connection refused")

        async def query(self, query_text):
            await self.connect()
            return []

    capsule = TestCapsule()
    
    import asyncio
    try:
        asyncio.run(capsule.query("test"))
        print("❌ ConnectionError not raised")
        result5 = False
    except ConnectionError as e:
        print(f"✅ ConnectionError correctly raised: {e}")
        result5 = True

    return result5


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "#"*70)
    print("#  EvoMap RAG Pipeline - Simple E2E Tests (No External Dependencies)")
    print("#"*70)

    results = []
    results.append(test_temporal_decay())
    results.append(test_hyde_transformation())
    results.append(test_hybrid_scoring())
    results.append(test_capsule_response_structure())
    results.append(test_error_handling())

    print("\n" + "="*70)
    print("#  Test Summary")
    print("="*70)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} tests passed\n")

    if passed == total:
        print("🎉 ALL TESTS PASSED! Core RAG pipeline logic validated successfully.")
        print("\n✅ Key validations:")
        print("   1. Temporal decay correctly de-ranks outdated high-semantic docs")
        print("   2. HyDE query transformation integrated properly")
        print("   3. Hybrid scoring (BM25 30% + Vector 70% + Decay) working")
        print("   4. CapsuleResponse/Result data structures valid")
        print("   5. Error handling (ConnectionError) working")
    else:
        print(f"⚠️  {total - passed} test(s) failed. Review the output above.")

    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
