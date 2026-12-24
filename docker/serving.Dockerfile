FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /bin/uv
WORKDIR /app

# Cache the locked dependencies separately so editing the API only rebuilds the code layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

FROM python:3.11-slim
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 serving
COPY --from=builder /app/.venv ./.venv

# The model is downloaded from MLflow at startup.
COPY src/__init__.py src/config.py src/features.py src/serve.py ./src/
USER serving

EXPOSE 3000
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "3000"]
