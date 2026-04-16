import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime, timezone, timedelta
from evo_map_rag.capsule.atlas_client import AtlasClient, AtlasSearchResult

# --- Mock Data Constants ---
MOCK_URI = "mongodb+srv://test:test@cluster.test.mongodb.net/test"
MOCK_DB = "evo_map"
MOCK_COLL = "docs"
MOCK_INDEX = "default_search_index"

@pytest.fixture
def mock_atlas_client():
    """提供一个被 Mock 的 AtlasClient 实例"""
    client = AtlasClient(MOCK_URI, MOCK_DB, MOCK_COLL, MOCK_INDEX)
    # Mock 掉 motor 的所有底层组件
    client.client = MagicMock()
    client.db = MagicMock()
    client.collection = MagicMock()
    client._is_connected = True
    return client

@pytest.mark.asyncio
async def test_atlas_client_connect_success(mock_atlas_client):
    """测试连接成功的情况"""
    # Mock admin.command('ping') 返回成功
    mock_atlas_client.client.admin.command = AsyncMock(return_value={"ok": 1.0})
    
    # 重新执行 connect 以覆盖默认的 _is_connected
    mock_atlas_client._is_connected = False
    await mock_atlas_client.connect()
    
    assert mock_atlas_client._is_connected is True
    mock_atlas_client.client.admin.command.assert_called_with('ping')

@pytest.mark.asyncio
async def test_atlas_client_connect_fail(mock_atlas_client):
    """测试连接失败的情况"""
    mock_atlas_client.client.admin.command = AsyncMock(side_effect=Exception("Connection Refused"))
    mock_atlas_client._is_connected = False
    
    with pytest.raises(ConnectionError) as excinfo:
        await mock_atlas_client.connect()
    assert "Could not connect to Atlas" in str(excinfo.value)
    assert mock_atlas_client._is_connected is False

@pytest.mark.asyncio
async def test_hybrid_search_pipeline_logic(mock_atlas_client):
    """
    核心测试：验证聚合管道的构造逻辑是否符合预期。
    由于 motor 的 aggregate 返回的是一个异步迭代器，我们需要 Mock 这个过程。
    """
    query_text = "artificial intelligence"
    query_vector = [0.1, 0.2, 0.3]
    top_k = 5
    decay_lambda = 0.05
    
    # 模拟从 MongoDB 返回的文档数据
    now = datetime.now(timezone.utc)
    mock_doc = {
        "_id": "doc_123",
        "content": "Sample content about AI.",
        "combined_score": 0.85,
        "updated_at": now - timedelta(days=10),
        "metadata": {"author": "Vivian"}
    }

    # Mock aggregate 的异步迭代行为
    async def mock_aggregate_iter(pipeline):
        # 这里可以做更深度的检查：检查 pipeline 的具体结构
        # 1. 检查是否有 $search 阶段
        assert any("$search" in stage for stage in pipeline)
        # 2. 检查是否有 temporal decay 相关的 $addFields
        assert any("temporal_multiplier" in stage.get("$addFields", {}) for stage in pipeline)
        # 3. 检查是否有分数融合
        assert any("combined_score" in stage.get("$addFields", {}) for stage in pipeline)
        
        # 返回 mock 数据
        yield mock_doc

    mock_atlas_client.collection.aggregate = MagicMock(side_effect=mock_aggregate_iter)

    # 执行搜索
    results = await mock_atlas_client.hybrid_search(
        query_text=query_text,
        query_vector=query_vector,
        top_k=top_k,
        decay_lambda=decay_lambda
    )

    # 验证结果
    assert len(results) == 1
    assert isinstance(results[0], AtlasSearchResult)
    assert results[0].doc_id == "doc_123"
    assert results[0].score == 0.85
    assert results[0].metadata["author"] == "Vivian"

@pytest.mark.asyncio
async def test_hybrid_search_error_handling(mock_atlas_client):
    """测试查询过程中发生异常的情况"""
    mock_atlas_client.collection.aggregate = MagicMock(side_effect=Exception("Aggregation failed"))

    with pytest.raises(Exception) as excinfo:
        await mock_atlas_client.hybrid_search("test", [0.1])
    assert "Aggregation failed" in str(excinfo.value)

if __name__ == "__main__":
    # 如果直接运行此脚本进行本地快速测试
    import pytest
    pytest.main([__file__])
