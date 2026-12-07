# MycelScan container image for Cloudflare Containers (must be linux/amd64).
FROM --platform=linux/amd64 python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only PyTorch: avoids ~2.5 GB of NVIDIA CUDA packages the container can't use.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt gunicorn

# Only what the web app needs at runtime.
COPY app.py database.py ./
COPY templates ./templates
COPY static ./static
COPY models/mycelscan_resnet18_v1.7.pth ./models/

EXPOSE 8080

# One worker so the model is loaded once; threads handle concurrent requests.
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "4", "--timeout", "300", "app:app"]
