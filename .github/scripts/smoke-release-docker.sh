#!/usr/bin/env bash
set -euo pipefail

image="${1:?pass the locally loaded image}"
fixture="$(mktemp -d)"
container=""
cleanup() {
    if [[ -n "$container" ]]; then
        docker logs "$container"
        docker rm -f "$container" >/dev/null
    fi
    rm -rf "$fixture"
}
trap cleanup EXIT

# The existing data volume is mounted at the path used by the release.
printf 'keep existing data\n' > "$fixture/keep.txt"
printf 'web:\n  host: 0.0.0.0\n  port: 8080\n' > "$fixture/config.yaml"
container="$(docker run -d -p 127.0.0.1::8080 -v "$fixture:/app/data" "$image")"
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
docker exec "$container" test -s /app/web/index.html
docker exec "$container" cmp /app/web/index.html /app/data/served.html
grep -qx 'keep existing data' "$fixture/keep.txt"
docker exec "$container" ffmpeg -version
docker exec "$container" ffprobe -version
docker exec "$container" wkhtmltopdf --version
