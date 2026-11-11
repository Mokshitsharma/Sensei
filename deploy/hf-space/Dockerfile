# Hugging Face Space for Sensei: clones the GitHub repo and builds its Dockerfile's
# steps. Keeps model binaries out of the Space repo (HF rejects non-LFS binaries).
# Source: the private repo's app branch. The read-only token is the Space secret
# GITHUB_TOKEN, mounted for this one step; this stage is not part of the final
# image and .git is removed, so the token is not kept in any image layer.
FROM python:3.11-slim AS source
ARG SENSEI_REPO=Mokshitsharma/sensei-private
ARG SENSEI_BRANCH=horizon-backtest
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates
RUN --mount=type=secret,id=GITHUB_TOKEN,mode=0444,required=true \
    git clone --depth 1 --branch "$SENSEI_BRANCH" \
      "https://x-access-token:$(cat /run/secrets/GITHUB_TOKEN)@github.com/$SENSEI_REPO.git" /src \
    && rm -rf /src/.git

FROM python:3.11-slim AS builder
WORKDIR /build
COPY --from=source /src/requirements.txt /src/requirements-app.txt ./
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt -r requirements-app.txt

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
COPY --from=source /src/config/ ./config/
COPY --from=source /src/results/ ./results/
# Precomputed app data + chart/verifier prices. api/data_sync.py refreshes them
# in place from GitHub (needs write access), so a new day needs no rebuild.
COPY --from=source /src/deploy/data/ ./deploy/data/
COPY --from=source /src/deploy/prices/ ./deploy/prices/
RUN mkdir -p /app/data && chown -R sensei:sensei /app/data /app/deploy

ENV KMP_DUPLICATE_LIB_OK=TRUE \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860 \
    SENSEI_ENABLE_PREWARM=1 \
    SENSEI_DATA_REPO=Mokshitsharma/sensei-private \
    SENSEI_DATA_BRANCH=horizon-backtest

USER sensei
RUN python -c "from transformers import pipeline; pipeline('text-classification', model='ProsusAI/finbert')"
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/api/live' % os.environ.get('PORT','7860'), timeout=3)"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --timeout-graceful-shutdown 25"]
