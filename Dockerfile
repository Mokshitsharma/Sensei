# Two stages: wheels are built/installed in a builder, the runtime image only
# gets the installed site-packages and the app, and runs as uid 1000
# (also what Hugging Face Spaces expects).
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.11-slim
WORKDIR /app

# libgomp1: OpenMP runtime needed by scikit-learn / torch wheels
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 sensei

COPY --from=builder /install /usr/local
COPY src/ ./src/
COPY api/ ./api/
COPY scripts/ ./scripts/
COPY models/ ./models/
RUN mkdir -p /app/data && chown -R sensei:sensei /app/data

ENV KMP_DUPLICATE_LIB_OK=TRUE \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860

USER sensei
# Bake FinBERT (~440 MB) into the image so the first news request doesn't download it.
RUN python -c "from transformers import pipeline; pipeline('text-classification', model='ProsusAI/finbert')"
# HF Spaces (Docker) expects the app on 7860; Render/Railway inject $PORT.
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/api/live' % os.environ.get('PORT','7860'), timeout=3)"

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --timeout-graceful-shutdown 25"]
