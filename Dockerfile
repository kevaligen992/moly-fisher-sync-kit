FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY config ./config
COPY docs ./docs
COPY src ./src
COPY tests ./tests

EXPOSE 8080

CMD ["python3", "-m", "moly_fisher_sync", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/tmp/moly_fisher_sync.sqlite3"]
