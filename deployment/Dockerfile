# One image for all application services (api, etl, trainer, materialize, producer, consumer);
# the service is selected by the compose `command`.
FROM python:3.13.14-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

# libgomp1: OpenMP runtime required by LightGBM wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data/raw /app/data/processed \
    && chown -R app:app /app

COPY --chown=app:app src/ src/
COPY --chown=app:app api/ api/
COPY --chown=app:app streaming/ streaming/
COPY --chown=app:app sql/ sql/
COPY --chown=app:app scripts/materialize_online.py scripts/
COPY --chown=app:app models/ models/

USER app

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
