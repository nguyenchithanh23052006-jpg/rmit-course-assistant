# Backend API image.
#
#   docker build -t rmit-api .                                   # slim: Gemini embeddings (Render)
#   docker build --build-arg LOCAL_EMBEDDINGS=true -t rmit-api . # full: local e5 model (+PyTorch)
#
# Layers are ordered from "changes rarely" to "changes often", so editing
# app code only rebuilds the last, tiny layer.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

# Run as a normal user (UID 1000), not root: if the app is ever compromised,
# the attacker can't modify the system inside the container.
RUN useradd --create-home --uid 1000 appuser && mkdir /app && chown appuser /app
WORKDIR /app

# true  = install PyTorch + sentence-transformers and bake in the e5 model
#         (~2.8 GB image, ~1 GB RAM) for EMBEDDING_PROVIDER=local.
# false = no PyTorch (small image, ~100-200 MB RAM) for EMBEDDING_PROVIDER=gemini.
ARG LOCAL_EMBEDDINGS=false
ARG EMBEDDING_MODEL=intfloat/multilingual-e5-small

# Copy only the requirement files first: this slow layer is then cached
# until the requirements change.
COPY requirements.txt requirements-local.txt ./
RUN pip install -r requirements.txt && \
    if [ "$LOCAL_EMBEDDINGS" = "true" ]; then \
        # CPU-only PyTorch first: the default Linux wheel bundles GBs of CUDA.
        pip install --index-url https://download.pytorch.org/whl/cpu torch && \
        pip install -r requirements-local.txt; \
    fi

USER appuser

# Download at build time so containers start fast and need no internet for
# these files: the tokenizer (always, for chunking) and the model (if local).
RUN python -c "from huggingface_hub import hf_hub_download as d; d('${EMBEDDING_MODEL}', 'sentencepiece.bpe.model')" && \
    if [ "$LOCAL_EMBEDDINGS" = "true" ]; then \
        python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}')"; \
    fi
# Use only the downloaded copies at runtime; never call the Hugging Face API.
ENV HF_HUB_OFFLINE=1

# Application code (changes most often, so it comes last).
COPY --chown=appuser app/ app/
COPY --chown=appuser sql/ sql/

EXPOSE 8000
# Render tells the app which port to use via $PORT; locally we default to 8000.
# `sh -c` is needed so that ${PORT:-8000} is expanded.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
