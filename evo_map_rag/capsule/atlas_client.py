from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
import logging
import motor.motor_asyncio
from pydantic import BaseModel, Field

# 配置日志
logger = logging.getLogger(__name__)

class AtlasSearchResult(BaseModel):
    """封装从 Atlas 返回的单个搜索结果"""
    doc_id: str
    content: str
    score: float
    metadata: Dict[str, Any]
    updated_at: datetime

class AtlasClient:
    """
    生产级 MongoDB Atlas Search 异步客户端。
    实现 Hybrid Search (BM25 + Vector) 以及 Server-side Temporal Decay Scoring。
    """

    def __init__(
        self, 
        connection_uri: str, 
        database: str, 
        collection: str, 
        search_index: str
    ):
        self.client = motor.motor_asyncio.AsyncIOMotorClient(connection_uri)
        self.db = self.client[database]
        self.collection = self.db[collection]
        self.search_index = search_index
        self._is_connected = False

    async def connect(self):
        """检查并建立连接"""
        try:
            # 发送一个 ping 命令来验证连接
            await self.client.admin.command('ping')
            self._is_connected = True
            logger.info("Successfully connected to MongoDB Atlas.")
        except Exception as e:
            self._is_connected = False
            logger.error(f"Failed to connect to MongoDB Atlas: {e}")
            raise ConnectionError(f"Could not connect to Atlas: {e}")

    async def close(self):
        """关闭客户端"""
        self.client.close()
        self._is_connected = False
        logger.info("MongoDB Atlas connection closed.")

    async def hybrid_search(
        self, 
        query_text: str, 
        query_vector: List[float], 
        top_k: int = 10,
        decay_lambda: float = 0.1
    ) -> List[AtlasSearchResult]:
        """
        执行混合检索聚合管道。
        
        :param query_text: 文本查询关键词 (BM25)
        :param query_vector: 向量查询向量 (Vector Search)
        :param top_k: 返回结果数量
        :param decay_lambda: 时间衰减系数 (λ)
        :return: 排序后的结果列表
        """
        if not self._is_connected:
            await self.connect()

        now = datetime.now(timezone.utc)

        # 构建复杂的聚合管道
        pipeline = [
            # 1. Hybrid Search Stage
            {
                "$search": {
                    "index": self.search_index,
                    "compound": {
                        "should": [
                            {
                                "text": {
                                    "query": query_text,
                                    "path": "content"
                                }
                            },
                            {
                                "knnBeta": {
                                    "vector": query_vector,
                                    "path": "embedding",
                                    "k": top_k
                                }
                            }
                        ]
                    }
                }
            },
            # 2. Temporal Decay Calculation Stage
            # 计算当前时间与文档 updated_at 的天数差
            {
                "$addFields": {
                    "days_diff": {
                        "$divide": [
                            {"$subtract": [now, "$updated_at"]},
                            1000 * 60 * 60 * 24  # 毫秒转天
                        ]
                    }
                }
            },
            # 计算衰减系数: multiplier = exp(-λ * days_diff)
            {
                "$addFields": {
                    "temporal_multiplier": {
                        "$exp": { 
                            "$multiply": [-decay_lambda, "$days_diff"] 
                        }
                    }
                }
            },
            # 3. Score Fusion Stage
            # 融合搜索分数 (使用 $$SEARCH_SCORE) 与时间乘数
            {
                "$addFields": {
                    "combined_score": {
                        "$multiply": ["$$SEARCH_SCORE", "$temporal_multiplier"]
                    }
                }
            },
            # 4. Sorting & Limiting
            { "$sort": { "combined_score": -1 } },
            { "$limit": top_k },
            # 5. Projection Stage (清洗返回数据)
            {
                "$project": {
                    "_id": 1,
                    "content": 1,
                    "combined_score": 1,
                    "updated_at": 1,
                    "metadata": 1
                }
            }
        ]

        try:
            cursor = self.collection.aggregate(pipeline)
            results = []
            async for doc in cursor:
                results.append(
                    AtlasSearchResult(
                        doc_id=str(doc["_id"]),
                        content=doc["content"],
                        score=doc["combined_score"],
                        metadata=doc.get("metadata", {}),
                        updated_at=doc["updated_at"]
                    )
                )
            return results
        except Exception as e:
            logger.error(f"Error during Atlas Search execution: {e}")
            raise e

if __name__ == "__main__":
    # 仅用于本地快速调试 (Mock usage)
    import asyncio

    async def test():
        client = AtlasClient(
            connection_uri="mongodb+srv://user:pass@cluster.mongodb.net/test",
            database="evo_map",
            collection="docs",
            search_index="default"
        )
        try:
            await client.connect()
            res = await client.hybrid_search("hello", [0.1]*1536)
            print(f"Found {len(res)} results")
        except Exception as e:
            print(f"Test failed: {e}")
        finally:
            await client.close()

    asyncio.run(test())
