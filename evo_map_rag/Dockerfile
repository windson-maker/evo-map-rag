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
