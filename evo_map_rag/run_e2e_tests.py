#!/usr/bin/env python3
"""Run E2E RAG Pipeline Integration Tests"""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, patch

from evo_map_rag.capsule.atlas_search_capsule import AtlasSearchCapsule
from evo_map_rag.capsule.base import CapsuleResponse, SearchResult
from evo_map_rag.core.hybrid_rag_engine import HybridRAGEngine


# =============================================================================
# TEST 1: End-to-End Pipeline with Temporal Decay
# =============================================================================

async def test_e2e_pipeline_with_temporal_decay():
    """核心测试：验证全链路流程中，时间衰减能有效降低过旧文档的排名"""
    print("\n" + "="*70)
    print("🧪 Test 1: End-to-End Pipeline with Temporal Decay")
    print("="*70)
    
    engine = HybridRAGEngine(bm25_weight=0.3, vector_weight=0.7, temporal_decay_lambda=0.01)
    capsule = AtlasSearchCapsule(
        mongodb_uri="mongodb+srv://test:test@cluster.test.mongodb.net/test",
        database_name="test_db",
        collection_name="test_coll",
        search_index="test_index",
        engine=engine
    )
    
    now = datetime.now()
    mock_raw_docs = [
        {
            "id": "doc_new",
            "content": "Latest 2026 RAG research and best practices.",
            "bm25": 0.6,
            "vector": 0.7,
            "timestamp": (now - timedelta(days=1)).isoformat(),
            "desc": "1 天前，中等语义匹配"
        },
        {
            "id": "doc_old",
            "content": "2025 outdated RAG paper with high semantic relevance.",
            "bm25": 0.95,
            "vector": 0.95,
            "timestamp": (now - timedelta(days=365)).isoformat(),
            "desc": "365 天前，极高语义匹配"
        },
        {
            "id": "doc_mid",
            "content": "A week old study on RAG systems.",
            "bm25": 0.5,
            "vector": 0.6,
            "timestamp": (now - timedelta(days=7)).isoformat(),
            "desc": "7 天前，中等语义匹配"
        }
    ]

    with patch.object(HybridRAGEngine, 'transform_query', new_callable=AsyncMock) as mock_transform:
        mock_transform.return_value = "hypothetical answer about RAG"
        
        with patch.object(AtlasSearchCapsule, '_fetch_from_mongodb', new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = mock_raw_docs
            
            query_text = "What are the latest RAG techniques?"
            response = await capsule.query(query_text, top_k=3)

    print(f"Query: {query_text}")
    print(f"Transformed: {response.transformed_query}")
    print(f"\nResults order: {[r.doc_id for r in response.results]}")
    
    ids = [res.doc_id for res in response.results]
    new_index = ids.index("doc_new")
    old_index = ids.index("doc_old")
    
    if new_index == 0 and old_index == 2:
        print(f"✅ doc_new (index {new_index}) correctly placed BEFORE doc_old (index {old_index})")
    else:
        print(f"❌ Temporal decay failed! Expected order: [doc_new, doc_mid, doc_old], Got: {ids}")
        return False

    print("✅ Test 1 PASSED: Temporal decay correctly de-ranks outdated docs\n")
    return True


# =============================================================================
# TEST 2: HyDE Transformation Flow
# =============================================================================

async def test_hyde_transformation_flow():
    """验证 HyDE 查询转换集成到 Capsule 查询流程"""
    print("\n" + "="*70)
    print("🧪 Test 2: HyDE Transformation Flow")
    print("="*70)
    
    engine = HybridRAGEngine()
    capsule = AtlasSearchCapsule(
        mongodb_uri="mongodb+srv://test:test@cluster.mongodb.net/test",
        database_name="test_db",
        collection_name="test_coll",
        search_index="test_index",
        engine=engine
    )
    
    query = "How to improve RAG retrieval accuracy?"
    
    with patch.object(HybridRAGEngine, 'transform_query', new_callable=AsyncMock) as mock_transform:
        mock_transform.return_value = f"HyDE: hypothetical answer to '{query}'"
        
        with patch.object(AtlasSearchCapsule, '_fetch_from_mongodb', new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = []
            
            response = await capsule.query(query)
            
            if mock_transform.called and response.transformed_query:
                print(f"Original query: {query}")
                print(f"HyDE transformed: {response.transformed_query}")
                print("✅ Test 2 PASSED: HyDE transformation integrated correctly\n")
                return True
            else:
                print("❌ HyDE transformation not applied\n")
                return False


# =============================================================================
# TEST 3: Hybrid Search Score Composition
# =============================================================================

async def test_hybrid_search_score_composition():
    """验证混合检索分数计算"""
    print("\n" + "="*70)
    print("🧪 Test 3: Hybrid Search Score Composition")
    print("="*70)
    
    engine = HybridRAGEngine(bm25_weight=0.3, vector_weight=0.7, temporal_decay_lambda=0.01)
    capsule = AtlasSearchCapsule(
        mongodb_uri="mongodb+srv://test:test@cluster.mongodb.net/test",
        database_name="test_db",
        collection_name="test_coll",
        search_index="test_index",
        engine=engine
    )
    
    now = datetime.now()
    mock_raw_docs = [
        {
            "id": "test_doc_1",
            "content": "RAG vector search documentation.",
            "bm25": 0.8,
            "vector": 0.9,
            "timestamp": now.isoformat()
        },
        {
            "id": "test_doc_2",
            "content": "Old RAG text search.",
            "bm25": 0.8,
            "vector": 0.5,
            "timestamp": (now - timedelta(days=100)).isoformat()
        }
    ]

    with patch.object(HybridRAGEngine, 'transform_query', new_callable=AsyncMock):
        with patch.object(AtlasSearchCapsule, '_fetch_from_mongodb', new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = mock_raw_docs
            
            response = await capsule.query("RAG search", top_k=2)

    print(f"Results count: {len(response.results)}")
    for i, res in enumerate(response.results, 1):
        print(f"  {i}. ID: {res.doc_id}, Score: {res.score:.4f}, "
              f"Temporal: {res.metadata.get('temporal_multiplier', 'N/A'):.4f}")
    
    if len(response.results) == 2 and all(res.score > 0 for res in response.results):
        print("✅ Test 3 PASSED: Hybrid search score composition validated\n")
        return True
    else:
        print("❌ Test 3 FAILED\n")
        return False


# =============================================================================
# TEST 4: CapsuleResponse Structure Validation
# =============================================================================

async def test_capsule_response_structure():
    """验证 CapsuleResponse 包含所有必需字段"""
    print("\n" + "="*70)
    print("🧪 Test 4: CapsuleResponse Structure Validation")
    print("="*70)
    
    engine = HybridRAGEngine()
    capsule = AtlasSearchCapsule(
        mongodb_uri="mongodb+srv://test:test@cluster.mongodb.net/test",
        database_name="test_db",
        collection_name="test_coll",
        search_index="test_index",
        engine=engine
    )
    
    mock_raw_docs = [
        {
            "id": "struct_test",
            "content": "Test document for structure validation.",
            "bm25": 0.7,
            "vector": 0.8,
            "timestamp": datetime.now().isoformat()
        }
    ]

    with patch.object(HybridRAGEngine, 'transform_query', new_callable=AsyncMock):
        with patch.object(AtlasSearchCapsule, '_fetch_from_mongodb', new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = mock_raw_docs
            
            response = await capsule.query("test")

    # 验证必需字段
    required_fields = ['original_query', 'transformed_query', 'results', 'execution_time_ms', 'metadata']
    result_fields = ['doc_id', 'content', 'score', 'metadata']
    
    all_ok = True
    for field in required_fields:
        if hasattr(response, field):
            print(f"  ✅ Response has '{field}'")
        else:
            print(f"  ❌ Response missing '{field}'")
            all_ok = False
    
    for res in response.results:
        for field in result_fields:
            if hasattr(res, field):
                print(f"  ✅ SearchResult has '{field}'")
            else:
                print(f"  ❌ SearchResult missing '{field}'")
                all_ok = False
    
    if all_ok:
        print("✅ Test 4 PASSED: CapsuleResponse structure validated\n")
        return True
    else:
        print("❌ Test 4 FAILED\n")
        return False


# =============================================================================
# TEST 5: Error Handling
# =============================================================================

async def test_error_handling():
    """验证错误处理"""
    print("\n" + "="*70)
    print("🧪 Test 5: Error Handling")
    print("="*70)
    
    engine = HybridRAGEngine()
    capsule = AtlasSearchCapsule(
        mongodb_uri="mongodb+srv://test:test@cluster.mongodb.net/test",
        database_name="test_db",
        collection_name="test_coll",
        search_index="test_index",
        engine=engine
    )
    
    # 测试连接失败
    with patch.object(capsule, '_connect', side_effect=ConnectionError("Atlas connection refused")):
        try:
            await capsule.query("test query")
            print("  ❌ Connection failure not raised")
            return False
        except ConnectionError as e:
            print(f"  ✅ ConnectionError correctly raised: {e}")
    
    print("✅ Test 5 PASSED: Error handling works correctly\n")
    return True


# =============================================================================
# MAIN
# =============================================================================

async def main():
    print("\n" + "#"*70)
    print("#  EvoMap RAG Pipeline Integration Tests")
    print("#"*70)
    
    results = []
    results.append(await test_e2e_pipeline_with_temporal_decay())
    results.append(await test_hyde_transformation_flow())
    results.append(await test_hybrid_search_score_composition())
    results.append(await test_capsule_response_structure())
    results.append(await test_error_handling())
    
    print("\n" + "="*70)
    print("#  Test Summary")
    print("="*70)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Full RAG pipeline validated successfully.")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Review the output above.")
    
    return passed == total


if __name__ == "__main__":
    success = asyncio.run(main())
    exit(0 if success else 1)
