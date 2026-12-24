# RocketLens: Node/Express GUI + Python explanation backend in one image.
#
#   docker compose up -d --build     -> http://localhost:3000
#
# data/, output/ and experiments/data/ are mounted as volumes (see
# docker-compose.yml), not baked in. Deployment guide: DEPLOY.md

# --- Stage 1: fetch the only Node dependency (express) ----------------------
FROM node:22-bookworm-slim AS node-deps
WORKDIR /deps
RUN npm init -y >/dev/null && npm install --omit=dev --no-audit --no-fund express@^5.2.1

# --- Stage 2: Python runtime + node binary ----------------------------------
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHON_BIN=python \
    NODE_ENV=production \
    PORT=3000 \
    MPLBACKEND=Agg \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache

# Node runtime copied from the official image (no apt/nodesource needed)
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node

WORKDIR /app

# Python deps first, for layer caching
COPY requirements-3_11.txt .
RUN pip install -r requirements-3_11.txt

# Optionally pre-download the UCR datasets used by predict_and_explain.py so the
# first request does not stall on a download. Disable with
#   docker compose build --build-arg PREFETCH_DATASETS=0
ARG PREFETCH_DATASETS=1
RUN if [ "$PREFETCH_DATASETS" = "1" ]; then \
      python -c "from sktime.datasets import load_UCR_UEA_dataset as l; \
[l(name=n, return_X_y=True) for n in ('FordA','AbnormalHeartbeat','StarLightCurves','HandOutlines')]"; \
    fi

COPY --from=node-deps /deps/node_modules /app/node_modules

# Application code (server.js expects predict_and_explain.py one level above RocketLens/)
COPY predict_and_explain.py .
COPY code/ code/
COPY experiments/exputils.py experiments/
COPY RocketLens/ RocketLens/

# The container runs as the host user (see docker-compose.yml), so make the
# sktime dataset cache writable for runtime downloads of other UCR datasets.
RUN mkdir -p /app/data /app/output /app/experiments/data \
 && chmod -R a+rwX /usr/local/lib/python3.11/site-packages/sktime/datasets/local_data

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod 755 /usr/local/bin/docker-entrypoint.sh

EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:3000/rocketlens-config.js').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["node", "RocketLens/server.js"]
