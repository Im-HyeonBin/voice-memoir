#!/bin/sh
# Once a week, pull security fixes for the base image, ffmpeg and system packages, and rebuild.
# The code is not changed (no git pull). The container is recreated only when the image changed (sessions are deleted then).
# cron: 30 5 * * 1 /home/docker/voice-memoir/deploy/refresh.sh >> /home/docker/voice-memoir-refresh.log 2>&1
set -e
cd "$(dirname "$0")/.."
echo "== $(date '+%F %T')"
docker compose -f deploy/compose.yml build --pull --build-arg REFRESH="$(date +%G-%V)" -q
docker compose -f deploy/compose.yml up -d
docker exec deploy-web-1 ffmpeg -version | head -1
