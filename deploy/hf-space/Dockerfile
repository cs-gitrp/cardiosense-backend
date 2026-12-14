# CardioSense API v2 on a Hugging Face Space (Docker SDK). Built by Hugging Face from the folder that
# deploy/hf-space/assemble.py writes; nothing here needs Docker on a developer machine.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/ml:/app \
    OMP_NUM_THREADS=2 \
    CARDIOSENSE_MODEL=/app/ml/registry/ptbxl71-combined-v1 \
    CARDIOSENSE_EXTRA_MODELS=/app/ml/registry/ptbxl71-light-v1,/app/ml/registry/ptbxl71-partial-v1 \
    CARDIOSENSE_PROXY_HOPS=1

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt
COPY . .

# Spaces run the container as user 1000; the app writes nothing but must be able to read everything
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user
EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
