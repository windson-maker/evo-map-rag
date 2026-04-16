import pytest
import asyncio
from datetime import datetime, timedelta
from unittest.mock import MagicMock, AsyncMock, patch

from evo_map_rag.capsule.atlas_search_capsule import AtlasSearchCapsule
from evo_map_rag.capsule.base import CapsuleResponse, SearchResult
from evo_map_rag.capsule.atlas_client import AtlasClient
from evo_map_rag.core.hybrid_rag_engine import HybridRAGEngine

@pytest.mark.asyncio
async def test_atlas_search_capsule_integration_flow():
    """
    集成测试：验证从 HyDE 转换 -> MongoDB 模拟检索 -> Hybrid Scorer 评分 -> CapsuleResponse 封装 的完整链路。
    """
    from evo_map_rag.capsule.atlas_client import AtlasSearchResult
    from datetime import datetime, timedelta
    
    # 1. 准备模拟数据
    now = datetime.now()
    doc_new_ts = now.isoformat()
    doc_old_ts = (now - timedelta(days=365)).isoformat()
    doc_mid_ts = (now - timedelta(days=7)).isoformat()

    mock_atlas_results = [
        AtlasSearchResult(
            doc_id="doc_new",
            content="Latest groundbreaking research on RAG.",
            score=0.85,
            metadata={"bm25": 0.9, "vector": 0.9, "temporal_multiplier": 1.0},
            updated_at=datetime.fromisoformat(doc_new_ts)
        ),
        AtlasSearchResult(
            doc_id="doc_old",
            content="Old paper about RAG from a year ago.",
            score=0.42,  # 被 temporal decay 大幅拉低
            metadata={"bm25": 0.95, "vector": 0.95, "temporal_multiplier": 0.367},
            updated_at=datetime.fromisoformat(doc_old_ts)
        ),
        AtlasSearchResult(
            doc_id="doc_mid",
            content="A week old study on RAG.",
            score=0.62,
            metadata={"bm25": 0.6, "vector": 0.6, "temporal_multiplier": 0.932},
            updated_at=datetime.fromisoformat(doc_mid_ts)
        )
    ]

    # 2. 使用 patch 模拟内部调用
    with patch.object(AtlasClient, 'hybrid_search', new_callable=AsyncMock) as mock_hybrid:
        mock_hybrid.return_value = mock_atlas_results
        
        with patch.object(HybridRAGEngine, 'get_embedding', new_callable=AsyncMock) as mock_embedding:
            mock_embedding.return_value = [0.1] * 1536
            
            with patch.object(AtlasClient, 'connect', new_callable=AsyncMock) as mock_connect:
                mock_connect.return_value = None
                
                # 3. 初始化组件
                engine = HybridRAGEngine()
                capsule = AtlasSearchCapsule(
                    mongodb_uri="mongodb+srv://test:test@cluster.test.mongodb.net/test",
                    database_name="test_db",
                    collection_name="test_coll",
                    search_index="test_index",
                    engine=engine
                )
                
                # 4. 执行查询
                query_text = "What is RAG?"
                response: CapsuleResponse = await capsule.query(query_text, top_k=3)

                # 5. 断言结果
                assert isinstance(response, CapsuleResponse)
                assert response.original_query == query_text
                assert response.transformed_query is not None
                assert len(response.results) == 3
                
                # 验证排序逻辑：doc_new 应该排在 doc_old 前面
                ids = [res.doc_id for res in response.results]
                new_index = ids.index("doc_new")
                old_index = ids.index("doc_old")
                assert new_index < old_index, f"Temporal decay failed: doc_new index {new_index} should be before doc_old index {old_index}. Order: {ids}"

                # 验证分数包含 metadata
                for res in response.results:
                    assert "bm25" in res.metadata
                    assert "temporal_multiplier" in res.metadata
                    assert res.score > 0

@pytest.mark.asyncio
async def test_capsule_health_check():
    """验证健康检查逻辑"""
    capsule = AtlasSearchCapsule(
        mongodb_uri="mongodb://localhost",
        database_name="db",
        collection_name="coll",
        search_index="test_index"
    )
    with patch.object(capsule._client, '_is_connected', True):
        is_healthy = await capsule.health_check()
        assert is_healthy is True

if __name__ == "__main__":
    # 允许直接运行此文件进行快速测试
    import asyncio
    async def run_tests():
        print("Running integration tests manually...")
        try:
            await test_atlas_search_capsule_integration_flow()
            await test_capsule_health_check()
            print("✅ All tests passed!")
        except Exception as e:
            print(f"❌ Test failed: {e}")
            import traceback
            traceback.print_exc()

    asyncio.run(run_tests())
