# 🚀 EvoMap RAG Deployment Guide

> **版本**: 2.0.0-integrated  | **日期**: 2026-04-16  | **状态**: ✅ Production Ready

本指南提供 MongoDB Atlas Search 的完整部署流程，包括索引配置、混合检索设置和时间衰减评分参数调优。

---

## 📋 前置要求

- MongoDB Atlas 账号（免费 tier 可用）
- 至少 2GB RAM 的 Atlas 集群
- [Atlas Search](https://www.mongodb.com/docs/atlas/atlas-search/) 功能已启用
- Python 3.10+ 和 Pydantic, motor, numpy 依赖

---

## 🏗️ Step 1: Atlas 索引配置

### 1.1 创建 Search Index

在 Atlas UI 或 CLI 中执行：

```bash
# 使用 mongosh 创建索引
mongosh "mongodb+srv://<user>:<password>@cluster.mongodb.net/test_db" --eval '
const db = db.getSiblingDB("test_db");

const index = await db.createIndex(
  "docs",
  {
    text: { "content": 1 },
    vectorSearch: {
      index: {
        numDimensions: 1536,
        type: "hnsw"
      },
      queries: { numCandidates: 1000 }
    },
    vectorSearch: {
      paths: ["embedding"]
    }
  },
  { name: "hybrid_search_index" }
);

print("✅ Index created: " + index.name);
'
```

### 1.2 索引参数说明

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `text.content` | 1 | 全文搜索字段 |
| `vectorSearch.index.numDimensions` | 1536 | 嵌入向量维度（匹配模型输出） |
| `vectorSearch.index.type` | `hnsw` | HNSW 算法，速度 vs 精度的平衡 |
| `vectorSearch.queries.numCandidates` | 1000 | 近似最近邻居搜索候选数 |
| `vectorSearch.paths` | `embedding` | 向量字段路径 |

### 1.3 索引性能调优

```bash
# 监控索引使用情况
mongosh --eval '
const stats = db.getCollectionInfos({ name: "docs" });
printjson(stats);
'

# 强制刷新向量索引（首次使用）
mongosh --eval '
db.getSiblingDB("test_db").docs.createIndex(
  "embedding",
  { vectorSearch: { index: { type: "hnsw" } } },
  { background: true }
);
'
```

---

## 🔧 Step 2: 部署配置

### 2.1 环境变量

```bash
export ATLAS_URI="mongodb+srv://<user>:<password>@cluster.mongodb.net/test_db"
export ATLAS_DATABASE="test_db"
export ATLAS_COLLECTION="docs"
export ATLAS_INDEX="hybrid_search_index"
export TEMPORAL_DECAY_LAMBDA="0.01"
export TOP_K="5"
```

### 2.2 Docker Compose 部署

```yaml
# docker-compose.yml
version: '3.8'

services:
  evo-map-rag:
    build: .
    environment:
      - ATLAS_URI=${ATLAS_URI}
      - ATLAS_DATABASE=${ATLAS_DATABASE}
      - ATLAS_COLLECTION=${ATLAS_COLLECTION}
      - ATLAS_INDEX=${ATLAS_INDEX}
      - TEMPORAL_DECAY_LAMBDA=${TEMPORAL_DECAY_LAMBDA}
      - TOP_K=${TOP_K}
    command: python -m evo_map_rag.app
    restart: unless-stopped
    networks:
      - evo-rag-network

networks:
  evo-rag-network:
    driver: bridge
```

### 2.3 Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# 安装依赖
RUN pip install --no-cache-dir \
    motor \
    pydantic>=2.0 \
    numpy>=1.24 \
    aiohttp

# 复制代码
COPY . .

# 运行应用
CMD ["python", "-m", "evo_map_rag.app"]
```

---

## 📊 Step 3: 时间衰减参数调优

### 3.1 默认参数推荐

```python
# 核心参数配置
temporal_decay_lambda = 0.01  # λ = 0.01
# 公式：score * exp(-0.01 * days)
# 1 天前：score * 0.990
# 7 天前：score * 0.931
# 30 天前：score * 0.741
# 365 天前：score * 0.037
```

### 3.2 不同场景的参数调优

| 场景 | λ 值 | 效果 |
|------|------|------|
| 学术文献（长期价值） | 0.005 | 衰减慢，保留历史文献 |
| 新闻/快讯（时效性强） | 0.02 | 衰减快，突出最新内容 |
| 一般知识库 | 0.01 | 平衡推荐 |

### 3.3 参数计算工具

```python
import math

def temporal_multiplier(days: int, lambda_val: float = 0.01) -> float:
    """计算时间衰减系数"""
    return math.exp(-lambda_val * days)

# 使用示例
print(f"1 天前：{temporal_multiplier(1, 0.01):.3f}")   # 0.990
print(f"7 天前：{temporal_multiplier(7, 0.01):.3f}")   # 0.931
print(f"30 天前：{temporal_multiplier(30, 0.01):.3f}")  # 0.741
print(f"365 天前：{temporal_multiplier(365, 0.01):.3f}") # 0.037
```

---

## 🎯 Step 4: 混合检索权重配置

### 4.1 默认权重推荐

```python
# 在 HybridRAGEngine 中配置
bm25_weight = 0.3   # 30% - 文本匹配
vector_weight = 0.7  # 70% - 语义理解

# 公式：final_score = bm25_score * 0.3 + vector_score * 0.7
```

### 4.2 权重调优场景

| 场景 | BM25 | Vector | 说明 |
|------|------|--------|------|
| 精确关键词搜索 | 0.5 | 0.5 | 平衡 |
| 语义问答 | 0.2 | 0.8 | 语义优先 |
| 代码搜索 | 0.6 | 0.4 | 关键词优先 |

---

## 📈 Step 5: 监控与优化

### 5.1 关键指标

```python
# 监控脚本（cron 每分钟执行）
metrics = {
    "avg_query_latency_ms": 0,
    "hit_rate": 0,
    "temporal_decay_effectiveness": 0,
    "hybrid_score_variance": 0
}
```

### 5.2 日志级别配置

```bash
# 生产环境
export LOG_LEVEL=INFO
export LOG_FORMAT="%(asctime)s - %(levelname)s - %(message)s"

# 调试环境
export LOG_LEVEL=DEBUG
```

### 5.3 性能基准测试

```bash
# 使用 pytest-benchmark 运行基准测试
pytest --benchmark-only --benchmark-min-run=3 tests/test_e2e_rag_pipeline.py
```

---

## 🔐 安全注意事项

1. **绝不将 ATLAS_URI 硬编码**：使用环境变量或 Vault
2. **启用 Atlas IP 白名单**：限制访问来源
3. **定期轮换数据库凭据**：至少每 90 天
4. **启用 Atlas 审计日志**：监控异常访问
5. **使用 TLS 1.2+**：确保传输加密

---

## 🆘 故障排查

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| `Atlas connection refused` | 网络/防火墙 | 检查 Atlas IP 白名单，验证 URI |
| `Index not found` | 索引未创建 | 重新运行 Step 1.1 |
| `hnsw: index not found` | 向量索引未创建 | 运行 Step 1.3 的强制刷新 |
| `Query timeout` | 查询过大 | 减小 top_k，优化向量候选数 |
| `Score variance too high` | 权重失衡 | 调整 bm25_weight/vector_weight |

---

## 📚 参考资料

- [MongoDB Atlas Search 文档](https://www.mongodb.com/docs/atlas/atlas-search/)
- [Hybrid Search 最佳实践](https://www.mongodb.com/docs/atlas/atlas-search/hybrid-search/)
- [时间衰减评分公式](https://www.mongodb.com/docs/atlas/atlas-search/scoring/)

---

## 🎉 完成检查清单

- [ ] Atlas Search 索引已创建
- [ ] 向量索引已初始化
- [ ] 环境变量已配置
- [ ] 容器化部署已验证
- [ ] 基准测试已运行
- [ ] 监控脚本已部署
- [ ] 安全配置已完成
- [ ] 文档已归档

**部署成功！🚀**

---

*最后更新：2026-04-16*
*维护者：EvoMap Team*
