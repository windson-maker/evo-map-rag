import time
import asyncio
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime

from evo_map_rag.capsule.base import BaseCapsule, CapsuleResponse, SearchResult
from evo_map_rag.capsule.atlas_client import AtlasClient, AtlasSearchResult
from evo_map_rag.core.hybrid_rag_engine import HybridRAGEngine

logger = logging.getLogger(__name__)

class AtlasSearchCapsule(BaseCapsule):
    """
    对接 MongoDB Atlas Search 的完整 Capsule 实现。
    利用 Atlas 服务端的高性能聚合管道进行混合检索与时间衰减评分。
    """

    def __init__(
        self,
        mongodb_uri: str,
        database_name: str,
        collection_name: str,
        search_index: str,
        engine: Optional[HybridRAGEngine] = None,
        decay_lambda: float = 0.01
    ):
        self.db_name = database_name
        self.coll_name = collection_name
        self.search_index = search_index
        
        # 初始化 Atlas 客户端
        self._client = AtlasClient(
            connection_uri=mongodb_uri,
            database=database_name,
            collection=collection_name,
            search_index=search_index
        )
        
        # 使用传入的引擎进行 Query Transformation (HyDE)
        self.engine = engine or HybridRAGEngine()
        self.decay_lambda = decay_lambda

    async def _connect(self):
        """确保连接已建立"""
        if not self._client._is_connected:
            await self._client.connect()

    async def query(self, query_text: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None) -> CapsuleResponse:
        start_time = time.perf_counter()
        
        try:
            await self._connect()
        except Exception as e:
            logger.error(f"Failed to connect to Atlas: {e}")
            raise ConnectionError(f"Atlas connection failed: {e}")

        try:
            # 1. Query Transformation (HyDE)
            # 提升检索质量，将原始问题转化为模拟答案
            transformed_query = await self.engine.transform_query(query_text)

            # 2. 获取向量 (Vector Embedding)
            # Atlas Hybrid Search 需要 query_vector 配合 text search
            query_vector = await self.engine.get_embedding(transformed_query)

            # 3. 执行 Atlas 聚合检索 (包含 Hybrid Search + Temporal Decay + Score Fusion)
            # 注意：此处直接利用了 Atlas 服务端完成的 scoring
            atlas_results: List[AtlasSearchResult] = await self._client.hybrid_search(
                query_text=transformed_query,
                query_vector=query_vector,
                top_k=top_k,
                decay_lambda=self.decay_lambda
            )

            # 4. 封装为 CapsuleResponse
            # 由于分数已经在服务端融合完毕，我们直接映射结果
            results = []
            for res in atlas_results:
                results.append(SearchResult(
                    doc_id=res.doc_id,
                    content=res.content,
                    score=res.score,
                    metadata={
                        **res.metadata,
                        "updated_at": res.updated_at.isoformat(),
                        "source": "mongodb_atlas_search"
                    }
                ))

            end_time = time.perf_counter()
            
            return CapsuleResponse(
                original_query=query_text,
                transformed_query=transformed_query,
                results=results,
                execution_time_ms=(end_time - start_time) * 1000,
                metadata={
                    "engine_version": "2.0.0-integrated",
                    "search_index": self.search_index,
                    "server_side_scoring": True
                }
            )
        except Exception as e:
            logger.error(f"AtlasSearchCapsule query failed: {e}")
            # Re-raise or return empty response depending on policy; here we re-raise to let caller handle it
            raise e

    async def health_check(self) -> bool:
        try:
            await self._connect()
            return self._client._is_connected
        except Exception as e:
            logger.error(f"AtlasSearchCapsule health check failed: {e}")
            return False

    async def close(self):
        """关闭资源"""
        await self._client.close()

if __name__ == "__main__":
    import asyncio
    
    async def main():
        # 测试用的配置 (请替换为实际的测试 URI)
        capsule = AtlasSearchCapsule(
            mongodb_uri="mongodb+srv://user:pass@cluster.mongodb.net/test",
            database_name="evo_map",
            collection_name="documents",
            search_index="default"
        )
        
        print("🚀 Testing Integrated AtlasSearchCapsule...")
        try:
            response = await capsule.query("How to solve RAG hallucination?")
            
            print(f"Query: {response.original_query}")
            print(f"Transformed: {response.transformed_query}")
            print(f"Time: {response.execution_time_ms:.2f}ms")
            print("-" * 30)
            for i, res in enumerate(response.results):
                print(f"{i+1}. [{res.score:.4f}] ID: {res.doc_id}")
                print(f"   Content: {res.content[:50]}...")
                print("-" * 30)
        except Exception as e:
            print(f"❌ Test failed: {e}")
        finally:
            await capsule.close()

    asyncio.run(main())
