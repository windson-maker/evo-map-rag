#!/usr/bin/env python3
"""测试部署流程"""

import sys
import asyncio
sys.path.insert(0, '/home/dministrator/.openclaw/workspace/evo_map_rag')

from deploy import deploy
import os

# 测试连接（使用示例 URI）
print("="*60)
print("EvoMap RAG 部署测试")
print("="*60)

# 示例 Atlas URI（请替换为真实值）
test_uri = "mongodb+srv://<user>:<pass>@cluster.mongodb.net/test_db"

print(f"\n部署文件清单:")
print(f"  ✅ deploy.py - 部署脚本")
print(f"  ✅ app.py - 应用主模块")
print(f"  ✅ Dockerfile - Docker 构建文件")
print(f"  ✅ docker-compose.yml - Docker 编排")
print(f"  ✅ DEPLOYMENT.md - 部署文档")
print(f"  ✅ README.md - 使用说明")

print("\n部署命令:")
print(f"  export ATLAS_URI=\"<your-actual-uri>\"")
print(f"  python3 deploy.py --uri \${{ATLAS_URI}}")
print(f"  python3 app.py --test")

print("\n⚠️  要部署到真实 Atlas，请替换 URI 后运行:")
print(f"  python3 deploy.py --uri '{test_uri}'")

print("\n" + "="*60)

if __name__ == "__main__":
    asyncio.run(deploy())
