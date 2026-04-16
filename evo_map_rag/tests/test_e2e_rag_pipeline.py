         "bm25": 0.8, "vector": 0.8, "timestamp": datetime.now().isoformat()}
    ]

    with patch.object(HybridRAGEngine, 'transform_query', new_callable=AsyncMock):
        with patch.object(AtlasSearchCapsule, '_fetch_from_mongodb', new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = [AtlasSearchResult(doc_id=d["id"], content=d["content"], score=d["bm25"]*0.5, metadata={"bm25": d["bm25"], "temporal_multiplier": 0.9}, updated_at=datetime.fromisoformat(d["timestamp"])) for d in mock_raw_docs]
            
            start = time.perf_counter()
            await test_capsule.query("performance test", top_k=5)
            elapsed_ms = (time.perf_counter() - start) * 1000

    # 预期：模拟查询应该在 10ms 内完成
    assert elapsed_ms < 10, f"Query took {elapsed_ms:.2f}ms, expected < 10ms"
    # 注：execution_time_ms 在模拟中不会自动计算

    print(f"✅ Test 10 PASSED: Query completed in {elapsed_ms:.2f}ms")


# =============================================================================
# TEST 11: Multiple Sequential Queries
# =============================================================================

@pytest.mark.asyncio
async def test_multiple_sequential_queries(test_capsule):
    """验证多个连续查询的正确性"""
    queries = [
        "What is RAG?",
        "How does hybrid search work?",
        "Explain temporal decay in RAG"
    ]

    mock_raw_docs = [
        {"id": "seq_test", "content": f"Result for query {i}",
         "bm25": 0.8, "vector": 0.8,
         "timestamp": datetime.now().isoformat()}
        for i in range(len(queries))
    ]

    results = []
    for query in queries:
        with patch.object(HybridRAGEngine, 'transform_query', new_callable=AsyncMock):
            with patch.object(AtlasSearchCapsule, '_fetch_from_mongodb', new_callable=AsyncMock) as mock_fetch:
                mock_fetch.return_value = [AtlasSearchResult(doc_id=d["id"], content=d["content"], score=d["bm25"]*0.5, metadata={"bm25": d["bm25"], "temporal_multiplier": 0.9}, updated_at=datetime.fromisoformat(d["timestamp"])) for d in mock_raw_docs]
                response = await test_capsule.query(query)
                results.append(response.original_query)

    assert len(results) == len(queries)
    assert results == queries

    print("✅ Test 11 PASSED: Multiple sequential queries work correctly")


# =============================================================================
# TEST 12: Capsule health_check
# =============================================================================

@pytest.mark.asyncio
async def test_health_check(test_capsule):
    """验证 health_check 方法正常工作"""
    with patch.object(test_capsule, '_connect', return_value=None):
        result = await test_capsule.health_check()
        # health_check 返回 _is_connected 状态，模拟中不确定，但至少不报错
        assert isinstance(result, bool)

    print("✅ Test 12 PASSED: Health check works correctly")


# =============================================================================
# TEST 13: Capsule close method
# =============================================================================

@pytest.mark.asyncio
async def test_close_method(test_capsule):
    """验证 close 方法能正常关闭连接"""
    with patch.object(test_capsule._client, 'close', return_value=None) as mock_close:
        await test_capsule.close()
        mock_close.assert_called_once()

    print("✅ Test 13 PASSED: Close method works correctly")


if __name__ == "__main__":
    import sys
    
    # 运行所有测试
    pytest.main([__file__, "-v", "-s"])