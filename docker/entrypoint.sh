#!/bin/sh
# Runtime entrypoint. Four steps run here, so an agent image is the runtime and nothing
# else (steps 1, 3 and 4 used to be left to each agent's own Dockerfile):
#
#   1. The bundle: with BUNDLE_ARTIFACT set it is pulled from the registry at start
#      (bundle_pull.py); otherwise the image's own /bundle (or $1) is used, as before.
#   2. The diary reader's config, when the memory volume carries one (DAFFYNE_CONFIG).
#      It is exported before step 3, whose litestream branch execs the agent.
#   3. Memory replication: with MEMORY_REPLICA_BUCKET set, litestream replicates
#      /techne/techne.db to gs://<bucket>/<agent>/techne and supervises the agent.
#   4. The agent: seeded, then served (run.sh).
set -eu

BUNDLE="$(python3 /usr/local/bin/bundle_pull.py "${1:-/bundle}")"

# A diary beside the memory (#265): when the memory volume carries a Daffyne config and
# nothing set DAFFYNE_CONFIG, point the reader at it. The bundle's memory.recall_sources
# decides whether it is consulted; Daffyne opens its index read-only.
if [ -z "${DAFFYNE_CONFIG:-}" ] && [ -f "${TECHNE_HOME:-/techne}/daffyne.yaml" ]; then
  export DAFFYNE_CONFIG="${TECHNE_HOME:-/techne}/daffyne.yaml"
fi

if [ -n "${MEMORY_REPLICA_BUCKET:-}" ]; then
  NAME="${AGENT_NAME:-$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["name"])' "$BUNDLE/agent.yaml")}"
  cat > /tmp/litestream.yml <<YAML
dbs:
  - path: ${TECHNE_HOME:-/techne}/techne.db
    replicas:
      - type: gcs
        bucket: ${MEMORY_REPLICA_BUCKET}
        path: ${NAME}/techne
YAML
  exec litestream replicate -config /tmp/litestream.yml -exec "/usr/local/bin/run.sh $BUNDLE"
fi

exec /usr/local/bin/run.sh "$BUNDLE"
