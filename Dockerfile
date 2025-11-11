# Dockerfile for Video Stylization Pipeline
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    ffmpeg \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy application code
COPY video_stylizer.py .
COPY api_server.py .

# Create directories
RUN mkdir -p /app/work /app/models /app/loras /app/input /app/output

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
    CMD python3 -c "import requests; requests.get('http://localhost:8000/health')"

# Run API server
CMD ["python3", "api_server.py"]


# ===========================================================================
# requirements.txt
# ===========================================================================
# Save this as requirements.txt in the same directory
#
# torch>=2.0.0
# torchvision>=0.15.0
# diffusers>=0.21.0
# transformers>=4.30.0
# accelerate>=0.20.0
# opencv-python>=4.8.0
# numpy>=1.24.0
# pillow>=10.0.0
# fastapi>=0.100.0
# uvicorn[standard]>=0.23.0
# python-multipart>=0.0.6
# scenedetect[opencv]>=0.6.2
# pydantic>=2.0.0
# safetensors>=0.3.1


# ===========================================================================
# docker-compose.yml
# ===========================================================================
# Save this as docker-compose.yml for easy deployment
#
# version: '3.8'
# 
# services:
#   video-stylizer:
#     build: .
#     ports:
#       - "8000:8000"
#     volumes:
#       - ./models:/app/models
#       - ./loras:/app/loras
#       - ./input:/app/input
#       - ./output:/app/output
#       - ./work:/app/work
#     environment:
#       - CUDA_VISIBLE_DEVICES=0
#       - MODEL_ID=runwayml/stable-diffusion-v1-5
#       - LORA_PATH=/app/loras/style.safetensors
#     deploy:
#       resources:
#         reservations:
#           devices:
#             - driver: nvidia
#               count: 1
#               capabilities: [gpu]
#     restart: unless-stopped


# ===========================================================================
# Build and run commands:
# ===========================================================================
# docker build -t video-stylizer .
# docker-compose up -d
# 
# Or run directly:
# docker run --gpus all -p 8000:8000 \
#   -v $(pwd)/models:/app/models \
#   -v $(pwd)/input:/app/input \
#   -v $(pwd)/output:/app/output \
#   video-stylizer