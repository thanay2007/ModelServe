ARG RUNTIME=cpu
FROM ghcr.io/astral-sh/uv:0.10.11 AS uv
FROM python:3.12-slim-bookworm AS cpu
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS gpu
RUN apt-get update && apt-get install -y --no-install-recommends python3 libgomp1 libseccomp2 ca-certificates && rm -rf /var/lib/apt/lists/*
FROM cpu AS cpu-runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libseccomp2 && rm -rf /var/lib/apt/lists/*
FROM gpu AS gpu-runtime
FROM ${RUNTIME}-runtime AS server
ARG RUNTIME=cpu
COPY --from=uv /uv /usr/bin/uv
WORKDIR /srv
ENV UV_PYTHON_DOWNLOADS=never PATH="/srv/.venv/bin:$PATH" PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra ${RUNTIME} && useradd -u 10001 -m serve && mkdir /srv/.data && chown serve /srv/.data
COPY . .
USER serve
EXPOSE 8000
CMD ["sh","-c","alembic upgrade head && exec uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1 --limit-concurrency 512"]
