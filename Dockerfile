# syntax=docker/dockerfile:1
#
# Imvera runs in Docker: the image carries Python, the locked dependencies and ExifTool.
#   docker build -t imvera .
#   docker run --rm -v imvera-data:/data -v ~/Pictures:/photos/pictures:ro imvera scan
# See README.md for a Docker Compose setup with several photo volumes.

ARG PYTHON_VERSION=3.14
ARG UV_VERSION=0.14.0

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# --- build: install the locked dependencies and imvera itself into /app/.venv -----------
FROM python:${PYTHON_VERSION}-slim-trixie AS build

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /src

# Dependencies first, so source edits don't invalidate this layer.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

# Non-editable install: the wheel bundles migrations/ and config/default.yaml.
COPY pyproject.toml uv.lock ./
COPY src ./src
COPY migrations ./migrations
COPY config ./config
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# --- runtime ----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-trixie AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libimage-exiftool-perl tini \
    && rm -rf /var/lib/apt/lists/*

ARG UID=1000
ARG GID=1000
RUN groupadd --gid "${GID}" imvera \
    && useradd --uid "${UID}" --gid "${GID}" --home-dir /home/imvera --create-home imvera \
    && mkdir -p /data /photos \
    && chown imvera:imvera /data

COPY --from=build /app/.venv /app/.venv
COPY docker/config.yaml /etc/imvera/config.yaml

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    IMVERA_CONFIG=/etc/imvera/config.yaml

# /data holds the SQLite catalog; photo folders are mounted under /photos.
VOLUME ["/data"]
WORKDIR /data
USER imvera

ENTRYPOINT ["tini", "--", "imvera"]
CMD ["--help"]
