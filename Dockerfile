# ---------------------------------------------------------------------------- #
# Stage 1 - build a wheel and install it (plus dependencies) into a venv
# ---------------------------------------------------------------------------- #
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[anthropic]"

# ---------------------------------------------------------------------------- #
# Stage 2 - minimal runtime image, non-root user
# ---------------------------------------------------------------------------- #
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="finance-research-agent" \
      org.opencontainers.image.description="Multi-agent financial research API (LangGraph, Pinecone, Tavily, Alpha Vantage)" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000 \
    APP_LOG_FORMAT=json

RUN groupadd --system app && useradd --system --gid app --home /app app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

# `finance-agent serve` reads APP_HOST / APP_PORT and routes uvicorn's logs
# through the application's (JSON) log formatter.
CMD ["finance-agent", "serve"]
