#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODES_CONF="${NODES_CONF:-${SCRIPT_DIR}/nodes.conf}"
if [[ ! -f "$NODES_CONF" ]]; then
  echo "Missing cluster config: ${NODES_CONF}" >&2
  echo "Copy ${SCRIPT_DIR}/nodes.conf.example to ${SCRIPT_DIR}/nodes.conf and edit for your nodes." >&2
  exit 2
fi
# shellcheck source=nodes.conf.example
source "$NODES_CONF"

for entry in "${NODES[@]}"; do
  IFS=: read -r rank host ip role target <<< "$entry"
  target="${target:-${SSH_USER:-$USER}@${ip}}"
  echo "Stopping nemochonk-vllm on ${host} (${ip})..."
  if [[ "$target" == "local" ]]; then
    docker rm -f nemochonk-vllm >/dev/null 2>&1 || true &
  else
    ssh -o BatchMode=yes "$target" "docker rm -f nemochonk-vllm >/dev/null 2>&1 || true" &
  fi
done
wait
echo "Stopped all 4 nemochonk-vllm containers."
