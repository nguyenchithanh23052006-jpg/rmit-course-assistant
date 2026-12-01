# Frontend image (Streamlit only: no PyTorch, no database driver, so it's small).
# Build from the project root:  docker build -f frontend/Dockerfile -t rmit-frontend .

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd --create-home appuser
WORKDIR /app

COPY frontend/requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=appuser frontend/streamlit_app.py .
# Theme and settings (Streamlit reads .streamlit/ from the working directory).
COPY --chown=appuser .streamlit/ .streamlit/
USER appuser

EXPOSE 8501
# API_URL (where the backend is) comes from the environment.
CMD ["sh", "-c", "streamlit run streamlit_app.py --server.port ${PORT:-8501} --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false"]
