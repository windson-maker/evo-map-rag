#!/usr/bin/env python3
"""EvoMap RAG 应用主模块"""

import os
import sys
import argparse
import asyncio
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 环境变量配置
def load_env():
    """加载环境变量"""
    env_vars = [
        ('ATLAS_URI', 'MongoDB Atlas connection URI'),
        ('ATLAS_DATABASE', 'Database name'),
        ('ATLAS_COLLECTION', 'Collection name'),
        ('ATLAS_INDEX', 'Search index name'),
        ('TEMPORAL_DECAY_LAMBDA', 'Temporal decay lambda'),
        ('TOP_K', 'Top-K results')
    ]
    for key, desc in env_vars:
        value = os.environ.get(key)
        if value is None:
            logger.warning(f"Environment variable {key} not set. Default: {desc}")
        else:
            logger.debug(f"Loaded {key}={value}")


def main():
    parser = argparse.ArgumentParser(description='EvoMap RAG Application')
    parser.add_argument('--query', type=str, help='Query text')
    parser.add_argument('--top-k', type=int, default=5, help='Top-K results')
    parser.add_argument('--test', action='store_true', help='Run health check')
    parser.add_argument('--deploy', action='store_true', help='Run deployment script')

    args = parser.parse_args()

    load_env()

    if args.deploy:
        from deploy import deploy
        logger.info("Running deployment script...")
        deploy()
    elif args.test:
        from deploy import run_health_check
        uri = os.environ.get('ATLAS_URI', '')
        if not uri:
            logger.error("ATLAS_URI environment variable not set")
            sys.exit(1)
        logger.info("Running health check...")
        success = run_health_check(uri, os.environ.get('ATLAS_DATABASE', 'test_db'),
                                   os.environ.get('ATLAS_COLLECTION', 'docs'),
                                   os.environ.get('ATLAS_INDEX', 'hybrid_search_index'))
        sys.exit(0 if success else 1)
    elif args.query:
        # 查询模式
        from capsule.atlas_search_capsule import AtlasSearchCapsule
        from capsule.base import CapsuleResponse

        uri = os.environ.get('ATLAS_URI')
        if not uri:
            logger.error("ATLAS_URI environment variable not set")
            sys.exit(1)

        decay_lambda = float(os.environ.get('TEMPORAL_DECAY_LAMBDA', '0.01'))
        top_k = int(os.environ.get('TOP_K', '5'))

        logger.info(f"Querying Atlas: query='{args.query}', top_k={top_k}, decay_lambda={decay_lambda}")

        capsule = AtlasSearchCapsule(
            mongodb_uri=uri,
            database_name=os.environ.get('ATLAS_DATABASE', 'test_db'),
            collection_name=os.environ.get('ATLAS_COLLECTION', 'docs'),
            search_index=os.environ.get('ATLAS_INDEX', 'hybrid_search_index'),
            decay_lambda=decay_lambda
        )

        response: CapsuleResponse = asyncio.run(capsule.query(args.query, top_k=top_k))

        print(f"\n{'='*60}")
        print(f"EvoMap RAG Query Results")
        print(f"Query: {args.query}")
        print(f"Top-K: {top_k}")
        print(f"Decay Lambda: {decay_lambda}")
        print(f"{'='*60}\n")

        for i, result in enumerate(response.results, 1):
            print(f"[{i}] Score: {result.score:.4f}")
            print(f"    Doc ID: {result.doc_id}")
            print(f"    Content: {result.content[:200]}...")
            print(f"    Metadata: {result.metadata}")
            print()

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
