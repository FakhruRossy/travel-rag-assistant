FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/hf-model

# Non-root user + model directory baked into the image
RUN useradd -m -u 1000 app \
    && mkdir -p /home/app/hf-model \
    && chown -R app:app /home/app

WORKDIR /app

COPY requirements.txt requirements-deploy.txt ./
RUN pip install -r requirements.txt

# Download the embedding model at build time (before COPY . so code changes keep this layer)
ARG EMBEDDING_MODEL=intfloat/multilingual-e5-small
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
USER app
RUN python -c "import os; from sentence_transformers import SentenceTransformer as S; from transformers import AutoTokenizer as T; m=os.environ['EMBEDDING_MODEL']; S(m, device='cpu'); T.from_pretrained(m)"
# Never download at runtime: a different model needs a rebuild
ENV HF_HUB_OFFLINE=1 \
    PRELOAD_MODEL=true \
    PORT=8000

COPY --chown=app:app . .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os, urllib.request as u; u.urlopen('http://localhost:%s/health' % os.environ['PORT'], timeout=4)" || exit 1

# One worker only: cache and rate limit live in process memory
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --workers 1"]
