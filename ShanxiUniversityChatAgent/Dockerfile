# 1. 基础镜像：使用官方的 Python 3.10 轻量级版本（slim 体积小）
FROM python:3.10-slim

# 2. 设置工作目录
WORKDIR /app

# 3. 安装系统级别的依赖（某些 Python 库编译或运行需要）
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 4. 复制依赖文件并安装（利用 Docker 缓存层，代码变了不会重新装包）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. 复制项目所有必需的文件（根据 .dockerignore 过滤）
COPY . .

# 6. 暴露 Flask 的端口
EXPOSE 5001

# 7. 启动命令（使用 flask 原生启动，指定 host 为 0.0.0.0）
CMD ["python", "app.py"]