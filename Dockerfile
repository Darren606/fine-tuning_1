# 使用官方Python运行时作为父镜像
# 选择带有CUDA的PyTorch镜像以支持GPU推理
# 例如，使用PyTorch 2.0.1 和 CUDA 11.7
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel



# 设置环境变量，防止Python输出缓存
ENV PYTHONUNBUFFERED=1

# 设置工作目录
WORKDIR /app

# 将 requirements.txt 复制到容器中
COPY requirements.txt .

# 安装 Python 依赖

# 安装 Python 依赖，并使用国内镜像源加速

# ... (Dockerfile 的前面部分)



# ... (Dockerfile 的前面部分)

# 复制冻结的依赖列表
COPY frozen_requirements.txt .
# 安装 Python 依赖（使用冻结的版本以确保兼容性），增加超时时间


# 安装 Python 依赖
# 主要使用 USTC 镜像源加速，并为 PyTorch 添加官方 CPU 索引
RUN pip install --no-cache-dir --timeout 1000 --retries 3 -r frozen_requirements.txt \
    -i https://pypi.mirrors.ustc.edu.cn/simple/ \
    --extra-index-url https://download.pytorch.org/whl/cpu
# ... (Dockerfile 的后面部分)

# ... (Dockerfile 的后面部分)
# 将 app.py 复制到容器中
COPY app.py .

# 将你的LoRA权重目录复制到容器中
COPY phi2-lora-2g/ ./phi2-lora-2g/

# （可选）如果你的基础模型不在Hugging Face Hub，或者你想包含它以避免首次启动时下载
# COPY phi2-finetune-2g/ ./phi2-finetune-2g/ # 这个目录似乎包含训练代码，部署不需要
# 通常，模型会在运行时自动从Hub下载，除非你已将其缓存或打包。这里我们假设模型会自动下载。

# 暴露端口 (FastAPI 默认端口是 8000)
EXPOSE 8000

# 定义启动命令
# 启动 uvicorn 服务器
CMD ["python", "app.py"]
# 或者使用 uvicorn 直接命令 (更常见)
# CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]