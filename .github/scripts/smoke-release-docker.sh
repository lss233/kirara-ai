#!/usr/bin/env bash
set -euo pipefail

image="${1:?pass the locally loaded image}"
fixture="$(mktemp -d)"
volume=""
container=""
cleanup() {
    local status=$?
    if [[ -n "$container" ]]; then
        if ((status != 0)); then
            docker logs "$container"
        fi
        docker rm -f "$container" >/dev/null
    fi
    if [[ -n "$volume" ]]; then
        docker volume rm "$volume" >/dev/null
    fi
    rm -rf "$fixture"
}
trap cleanup EXIT

# Docker owns the volume, including the venv created by the app as root.
volume="$(docker volume create)"
mount="type=volume,source=$volume,target=/app/data"
docker run --rm --mount "$mount" --entrypoint /bin/bash "$image" -ec '
    printf "keep existing data\n" > /app/data/keep.txt
    printf "web:\n  host: 0.0.0.0\n  port: 8080\n" > /app/data/config.yaml
'
container="$(docker run -d -p 127.0.0.1::8080 --mount "$mount" "$image")"
address="$(docker port "$container" 8080/tcp)"
ready=false
for ((attempt=0; attempt<60; attempt++)); do
    if curl --fail --silent --max-time 2 "http://$address/" -o "$fixture/served.html"; then
        ready=true
        break
    fi
    if [[ "$(docker inspect --format '{{.State.Running}}' "$container")" != true ]]; then
        break
    fi
    sleep 2
done
"$ready"
docker cp "$container:/app/web/index.html" "$fixture/index.html"
test -s "$fixture/index.html"
cmp "$fixture/index.html" "$fixture/served.html"
docker exec "$container" grep -qx 'keep existing data' /app/data/keep.txt
docker exec "$container" ffmpeg -version
docker exec "$container" ffprobe -version
docker exec "$container" wkhtmltopdf --version
