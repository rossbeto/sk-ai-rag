#!/usr/bin/env bash
# Smoke test of the built image (recorded model, hashing embedder): readiness, upload a document, wait until it is
# ingested, ask, expect a cited answer. Unique compose project, ephemeral ports, torn down on exit.
set -euo pipefail
image=${1:-sk-ai-rag:local}
project="sk-ai-rag-smoke-$$"
export IMAGE="$image" APP_PORT="" DB_PORT_HOST=""
compose() { docker compose -p "$project" "$@"; }
trap 'compose down -v --remove-orphans >/dev/null 2>&1 || true' EXIT
compose up -d --no-build --wait --wait-timeout 180 api
address=$(compose port api 8000)
curl -fsS "http://$address/readyz" | grep -q ready && echo "smoke: ready on $address"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/smoke.XXXXXX"); trap 'rm -rf -- "${tmp:?}"; compose down -v --remove-orphans >/dev/null 2>&1 || true' EXIT
printf 'Customers may request a refund within 30 days of purchase.\n' > "$tmp/policy.md"
doc=$(curl -fsS -F "file=@$tmp/policy.md" "http://$address/api/v1/documents")
doc_id=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["id"])' "$doc")
for _ in $(seq 30); do
  state=$(curl -fsS "http://$address/api/v1/documents/$doc_id" | python3 -c 'import json,sys; print(json.load(sys.stdin)["status"])')
  [[ "$state" != pending ]] && break
  sleep 1
done
echo "smoke: document $doc_id -> $state"
[[ "$state" == ready ]]
answer=$(curl -fsS -X POST "http://$address/api/v1/ask" -H 'Content-Type: application/json' -d '{"question":"Can I get a refund?"}')
echo "smoke: $answer" | head -c 300; echo
[[ "$answer" == *'"citations": [{'* || "$answer" == *'"citations":[{'* ]]
