# Sensei AI API container image (Render, Google Cloud Run or Hugging Face Spaces).
# Build context is the repo root, staged by E:\Career\deploy\deploy_hf.py.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    # FinBERT news sentiment. Without transformers the pipeline silently returns no sentiment.
    && pip install --no-cache-dir "transformers==4.44.2"

ENV HF_HOME=/app/.cache/huggingface \
    KMP_DUPLICATE_LIB_OK=TRUE \
    PYTHONUNBUFFERED=1 \
    SENSEI_ENABLE_PREWARM=1 \
    PORT=7860

COPY --chown=user src/ ./src/
COPY --chown=user api/ ./api/
COPY --chown=user models/ ./models/
COPY --chown=user config/ ./config/

# Download FinBERT at build time so the first request doesn't wait for it.
RUN mkdir -p /app/data /app/.cache \
    && python -c "from transformers import pipeline; pipeline('text-classification', model='ProsusAI/finbert', top_k=1)" \
    && chown -R user /app

USER user
EXPOSE 7860
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
