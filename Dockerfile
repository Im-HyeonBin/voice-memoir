# Voice Excavation online service. Runs on the CPU only (using the GPU once froze the entire home server).
# Model weights are not put in the image; they are mounted read-only (deploy/compose.yml).
FROM python:3.13-slim

WORKDIR /app
COPY web/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# ffmpeg parses files uploaded by others, so it needs security fixes often. deploy/refresh.sh changes the REFRESH value every week
# and rebuilds only this layer (the Python package layer stays as it is) to pick up the latest security build of ffmpeg and system packages.
ARG REFRESH=0
RUN apt-get update \
 && apt-get upgrade -y \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

COPY visual.py ./
COPY vm/ vm/
COPY web/ web/

RUN useradd --system --uid 10001 --home /tmp vm && mkdir -p /data && chown vm /data && chmod 700 /data
USER vm

ENV VM_DATA=/data VM_DEVICE=cpu VM_THREADS=3 VM_SCAN_WORKERS=1 VM_TRUST_PROXY=1 \
    HOME=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
EXPOSE 8600
HEALTHCHECK --interval=60s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8600/api/health', timeout=4)"
CMD ["uvicorn", "web.server:app", "--host", "0.0.0.0", "--port", "8600", "--no-access-log", "--no-server-header"]
