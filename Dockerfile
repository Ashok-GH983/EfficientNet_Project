FROM python:3.11-slim

WORKDIR /app

# System libraries required by Pillow / psycopg2 / matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid multi-GB CUDA downloads on CPU Spaces
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# HF Spaces runs as non-root UID 1000; ensure runtime directories are writable
RUN mkdir -p /app/artifacts/uploads /app/artifacts/visualizations/gradcam /tmp/matplotlib \
    && chmod -R 777 /app/artifacts /tmp/matplotlib

ENV MPLCONFIGDIR=/tmp/matplotlib
ENV PYTHONUNBUFFERED=1
ENV PORT=7860

EXPOSE 7860

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860"]
