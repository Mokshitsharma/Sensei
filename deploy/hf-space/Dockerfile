# Hugging Face Space for Sensei: clones the GitHub repo and builds its Dockerfile's
# steps. Keeps model binaries out of the Space repo (HF rejects non-LFS binaries).
FROM python:3.11-slim AS source
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && git clone --depth 1 https://github.com/Mokshitsharma/Sensei.git /src

FROM python:3.11-slim AS builder
WORKDIR /build
COPY --from=source /src/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 sensei
COPY --from=builder /install /usr/local
COPY --from=source /src/src/ ./src/
COPY --from=source /src/api/ ./api/
COPY --from=source /src/scripts/ ./scripts/
COPY --from=source /src/models/ ./models/
RUN mkdir -p /app/data && chown -R sensei:sensei /app/data

ENV KMP_DUPLICATE_LIB_OK=TRUE \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860

USER sensei
RUN python -c "from transformers import pipeline; pipeline('text-classification', model='ProsusAI/finbert')"
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/api/live' % os.environ.get('PORT','7860'), timeout=3)"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --timeout-graceful-shutdown 25"]
