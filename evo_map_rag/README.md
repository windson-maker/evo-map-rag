# EvoMap RAG - Hybrid RAG with Temporal Decay

## 🚀 快速部署

### 前置要求
- MongoDB Atlas 账号（已启用 Atlas Search）
- Python 3.10+ 和虚拟环境
- Docker（可选）

### 一键部署

```bash
# 1. 激活虚拟环境
source /home/dministrator/.openclaw/workspace/.venv/bin/activate

# 2. 安装依赖
pip install motor pydantic numpy aiohttp

# 3. 设置环境变量
export ATLAS_URI="mongodb+srv://<user>:<pass>@cluster.mongodb.net/test_db"
export ATLAS_DATABASE="test_db"
export ATLAS_COLLECTION="docs"
export ATLAS_INDEX="hybrid_search_index"
export TEMPORAL_DECAY_LAMBDA="0.01"
export TOP_K="5"

# 4. 运行部署脚本
python deploy.py --uri $ATLAS_URI

# 5. 运行健康检查
python app.py --test
```

### 查询模式

```bash
python app.py --query "What are the key features of EvoMap RAG?"
```

### Docker 部署

```bash
docker-compose up -d
# 健康检查
curl http://localhost:8000/health
```

## 📊 核心特性

- **混合检索**: BM25 (30%) + Vector (70%)
- **时间衰减**: 指数衰减 `score * exp(-λ * days)`
- **HyDE 转换**: 查询向模拟答案转换
- **Capsule 架构**: 模块化检索组件

## 📈 参数调优

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TEMPORAL_DECAY_LAMBDA` | 0.01 | 学术 0.005 / 新闻 0.02 |
| `TOP_K` | 5 | 返回结果数量 |
| `BM25_WEIGHT` | 0.3 | 关键词权重 |

## 🔧 故障排查

- **Index not found**: 运行 `python deploy.py --no-index` 重新创建
- **Connection refused**: 检查 Atlas IP 白名单
- **Query timeout**: 降低 `TOP_K` 或 `numCandidates`

## 📚 文档

- [DEPLOYMENT.md](./DEPLOYMENT.md) - 详细部署指南
- [capsule/atlas_client.py](./capsule/atlas_client.py) - Atlas 客户端
- [core/hybrid_rag_engine.py](./core/hybrid_rag_engine.py) - 混合检索引擎
