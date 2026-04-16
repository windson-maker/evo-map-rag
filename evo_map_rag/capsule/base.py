from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from datetime import datetime

@dataclass
class SearchResult:
    """单个搜索结果的封装"""
    doc_id: str
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    temporal_multiplier: Optional[float] = None

@dataclass
class CapsuleResponse:
    """Capsule 的统一响应格式"""
    original_query: str
    transformed_query: Optional[str] = None
    results: List[SearchResult] = field(default_factory=list)
    execution_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

class BaseCapsule:
    """所有 Capsule 的抽象基类"""
    async def query(self, query_text: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None) -> CapsuleResponse:
        raise NotImplementedError("Subclasses must implement query()")

    async def health_check(self) -> bool:
        """检查 Capsule 的连接状态或可用性"""
        raise NotImplementedError("Subclasses must implement health_check()")
