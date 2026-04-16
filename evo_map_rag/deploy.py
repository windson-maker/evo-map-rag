#!/usr/bin/env python3
import sys
sys.path.insert(0, '/home/dministrator/.openclaw/workspace/evo_map_rag')
"""EvoMap RAG 生产部署脚本"""

import os
import sys
import argparse
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def validate_atlas_connection(uri: str, database: str, collection: str, search_index: str) -> bool:
    """验证 Atlas 连接"""
    try:
        import motor.motor_asyncio
        client = motor.motor_asyncio.AsyncIOMotorClient(uri)
        result = await client.admin.command('ping')
        await client.close()
        if result.get('ok') == 1:
            logger.info(f"✅ Atlas connection verified: {database}.{collection}[{search_index}]")
            return True
        return False
    except Exception as e:
        logger.error(f"❌ Atlas connection failed: {e}")
        return False


def create_atlas_index(uri: str, database: str, collection: str, search_index: str) -> bool:
    """在 Atlas 中创建混合搜索索引"""
    logger.info("Creating MongoDB Atlas Search index...")
    try:
        import motor.motor_asyncio
        import asyncio

        async def create_index():
            # 修复模块导入路径
            sys.path.insert(0, '/home/dministrator/.openclaw/workspace/evo_map_rag')
            client = motor.motor_asyncio.AsyncIOMotorClient(uri)
            db = client[database]
            collection = db[collection]

            # 检查索引是否已存在
            existing_indexes = await collection.list_indexes().toArray()
            index_names = [idx.get('name', '') for idx in existing_indexes]

            if search_index in index_names:
                logger.info(f"Index '{search_index}' already exists, skipping creation")
                await client.close()
                return True

            # 创建混合搜索索引
            index_spec = {
                "text": {"content": 1},
                "vectorSearch": {
                    "index": {
                        "numDimensions": 1536,
                        "type": "hnsw"
                    },
                    "queries": {"numCandidates": 1000}
                },
                "vectorSearch": {"paths": ["embedding"]}
            }

            result = await collection.create_index(index_spec, name=search_index)
            if result.get('ok') == 1:
                logger.info(f"✅ Index '{search_index}' created successfully")
            else:
                logger.error(f"❌ Index creation failed: {result}")

            await client.close()
            return result.get('ok') == 1

        success = asyncio.run(create_index())
        return success

    except Exception as e:
        logger.error(f"❌ Index creation error: {e}")
        return False


def deploy():
    """执行生产部署"""
    parser = argparse.ArgumentParser(description='EvoMap RAG Deployment')
    parser.add_argument('--uri', required=True, help='MongoDB Atlas URI')
    parser.add_argument('--database', default='test_db', help='Database name')
    parser.add_argument('--collection', default='docs', help='Collection name')
    parser.add_argument('--index', default='hybrid_search_index', help='Search index name')
    parser.add_argument('--lambda-val', type=float, default=0.01, help='Temporal decay lambda')
    parser.add_argument('--top-k', type=int, default=5, help='Top-K results')
    parser.add_argument('--no-index', action='store_true', help='Skip index creation')

    args = parser.parse_args()

    logger.info("="*60)
    logger.info("EvoMap RAG Production Deployment")
    logger.info("="*60)

    # 部署步骤
async def deploy():
    """执行生产部署"""
    parser = argparse.ArgumentParser(description='EvoMap RAG Deployment')
    parser.add_argument('--uri', required=True, help='MongoDB Atlas URI')
    parser.add_argument('--database', default='test_db', help='Database name')
    parser.add_argument('--collection', default='docs', help='Collection name')
    parser.add_argument('--index', default='hybrid_search_index', help='Search index name')
    parser.add_argument('--lambda-val', type=float, default=0.01, help='Temporal decay lambda')
    parser.add_argument('--top-k', type=int, default=5, help='Top-K results')
    parser.add_argument('--no-index', action='store_true', help='Skip index creation')

    args = parser.parse_args()

    logger.info("="*60)
    logger.info("EvoMap RAG Production Deployment")
    logger.info("="*60)

    # 部署步骤
    steps = [
        ("Step 1/5", "Validate Atlas connection", validate_atlas_connection(args.uri, args.database, args.collection, args.index)),
        ("Step 2/5", "Create hybrid search index", create_atlas_index(args.uri, args.database, args.collection, args.index) if not args.no_index else True),
        ("Step 3/5", "Configure environment variables", configure_env(args)),
        ("Step 4/5", "Start Docker container", start_docker(args) if os.system("which docker > /dev/null 2>&1") == 0 else skip_docker(args)),
        ("Step 5/5", "Run health check", run_health_check(args.uri, args.database, args.collection, args.index)),
    ]

    success_count = 0
    for step_name, step_func, *args in steps:
        logger.info(f"\n{step_name}: {step_func.__name__}")
        if args:
            result = step_func(*args)
        else:
            result = step_func()
        if result:
            success_count += 1
            logger.info(f"✅ {step_func.__name__} completed")
        else:
            logger.warning(f"⚠️  {step_func.__name__} failed or skipped")

    logger.info("\n" + "="*60)
    logger.info(f"Deployment completed: {success_count}/5 steps successful")
    logger.info("="*60)

    return success_count == 5


def main():
    """部署脚本入口"""
    import asyncio
    import sys
    sys.path.insert(0, '/home/dministrator/.openclaw/workspace/evo_map_rag')
    asyncio.run(deploy())

    success_count = 0
    for step_name, step_func, *args in steps:
        logger.info(f"\n{step_name}: {step_func.__name__}")
        if args:
            result = step_func(*args)
        else:
            result = step_func()
        if result:
            success_count += 1
            logger.info(f"✅ {step_func.__name__} completed")
        else:
            logger.warning(f"⚠️  {step_func.__name__} failed or skipped")

    logger.info("\n" + "="*60)
    logger.info(f"Deployment completed: {success_count}/5 steps successful")
    logger.info("="*60)

    return success_count == 5


def configure_env(args):
    """配置环境变量"""
    env_vars = {
        'ATLAS_URI': args.uri,
        'ATLAS_DATABASE': args.database,
        'ATLAS_COLLECTION': args.collection,
        'ATLAS_INDEX': args.index,
        'TEMPORAL_DECAY_LAMBDA': str(args.lambda_val),
        'TOP_K': str(args.top_k)
    }
    for key, value in env_vars.items():
        os.environ[key] = value
        logger.debug(f"  Set {key}={value}")
    return True


def start_docker(args):
    """启动 Docker 容器"""
    import subprocess
    try:
        result = subprocess.run(
            ['docker-compose', 'up', '-d'],
            cwd='/home/dministrator/.openclaw/workspace/evo_map_rag',
            capture_output=True, text=True
        )
        if result.returncode == 0:
            logger.info(f"Docker output: {result.stdout}")
            return True
        else:
            logger.error(f"Docker compose failed: {result.stderr}")
            return False
    except Exception as e:
        logger.error(f"Docker error: {e}")
        return False


def skip_docker(args):
    """无 Docker 环境跳过"""
    logger.info("⚠️  Docker not available. Use manual deployment:")
    logger.info(f"  1. Configure Atlas index: mongosh --eval '{{createIndex(...)}}'")
    logger.info(f"  2. Set environment: export ATLAS_URI='{args.uri}'")
    logger.info(f"  3. Run app: python -m evo_map_rag.app")
    return True


def run_health_check(uri: str, database: str, collection: str, search_index: str) -> bool:
    """运行健康检查"""
    import motor.motor_asyncio
    import asyncio

    async def check():
        try:
            client = motor.motor_asyncio.AsyncIOMotorClient(uri)
            db = client[database]
            collection = db[collection]

            # 检查索引
            indexes = await collection.list_indexes().toArray()
            index_names = [idx.get('name', '') for idx in indexes]
            if search_index not in index_names:
                logger.error(f"Index '{search_index}' not found!")
                await client.close()
                return False

            # 测试查询
            query = {
                "text": {"query": "test"},
                "vectorSearch": {"queryVector": [0] * 1536, "path": "embedding", "numCandidates": 1000},
                "limit": 1
            }
            result = await collection.aggregate([{"$vectorSearch": query}]).toArray()
            if len(result) > 0:
                logger.info(f"✅ Health check passed. Query returned {len(result)} results")
            else:
                logger.warning(f"⚠️  Health check warning: No results returned")

            await client.close()
            return True
        except Exception as e:
            logger.error(f"❌ Health check failed: {e}")
            return False

    return asyncio.run(check())


if __name__ == "__main__":
    deploy()
