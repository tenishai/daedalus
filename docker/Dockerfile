# daedalus runtime base image. Agent images layer on top:
#   FROM ghcr.io/tenishai/daedalus-runtime:<tag>     (every vX.Y.Z release publishes it,
#                                    .github/workflows/release.yml; or a mirror of it in
#                                    your own registry)
#   COPY bundle/ /bundle            (the bundle baked in; or, with no COPY at all,
#                                    BUNDLE_ARTIFACT=<registry>/<agent>-bundle:current in the
#                                    pod's env and the runtime pulls it at start: bundle_pull.py)
#
# liminal is not on PyPI (techne is, as tenish-techne, since 0.20.0). Two ways to supply
# them, same image:
# (liminal's distribution is `tenish-liminal` since its 0.4.0, and was
# `tenishai-liminal` in 0.3.0; the import package is still `liminal`, which is
# what the build proofs below import. A sibling checkout must be at v0.4.0 or
# later: pip refuses a direct requirement whose name doesn't match the project.)
#   docker build -f docker/Dockerfile \
#     --build-context techne=../techne --build-context liminal=../liminal \
#     -t daedalus-runtime .                                (sibling checkouts)
#   docker build -f docker/Dockerfile \
#     --build-arg EXTRA_INDEX_URL=https://<index>/simple/ [--build-arg AR_TOKEN=…] \
#     -t daedalus-runtime .                                (a package index)
# AR_TOKEN authenticates a private Artifact Registry index; it is the token
# Gojira's generated CI passes to every build (2026-09-30). The arg is not
# called PIP_EXTRA_INDEX_URL: pip reads that name from the environment and a
# build ARG is environment for every later RUN of the stage. Either context
# may be given alone; whatever is missing comes from the index. Neither given
# for a package: the build stops and says which.
#
# Build stage: wheels only. Both source trees (including techne's .git history,
# which .dockerignore cannot reach since it's a separate named build context)
# stay confined to this stage and never reach the final image layers.
#
# Transport contract: the a2a transport defaults to host 127.0.0.1 port 9200,
# which is unreachable from outside the container (kubelet probes and the
# Service both connect from outside the pod's loopback namespace). Bundles
# deployed on this image MUST declare in their config:
#   transports: [{ kind: a2a, host: 0.0.0.0, port: 8080 }]
# host 0.0.0.0 so probes/Service can reach it; port 8080 to match this
# platform's APP_PORT (see EXPOSE below). Add an `auth` block (jwks_url,
# issuer, audience) to that transport; without one the boot line says NO AUTH
# and a warning goes to stderr.
# Empty stages that `--build-context techne=` / `--build-context liminal=`
# override by name; left alone they copy nothing (see the header).
# The tags the release workflow checks techne and liminal out at, to hand them in as the
# named contexts below. The build itself never reads these two: they are the pins, kept
# beside the floors they satisfy (techne's matches requirements-sources.txt).
ARG TECHNE_VERSION=0.21.0
# What gets installed; see the build stage for how to slim an image down.
ARG DAEDALUS_EXTRAS=a2a,slack,aws,claude-code
ARG VERTEX=1
ARG LIMINAL_VERSION=0.11.0
FROM scratch AS techne
FROM scratch AS liminal
# The diary reader (#265): a transcript diary as a techne recall source. The release
# workflow checks daffyne out at this tag and hands it in as the named context, as it
# does techne and liminal, so every published runtime image carries the reader and a
# bundle's `memory.recall_sources: [daffyne]` works on the room's runtime. A local build
# names a checkout with `--build-context daffyne=` (`make image DIARY=1`) or asks an
# index that has it with `--build-arg DIARY=1`; with neither, the image has no reader.
ARG DAFFYNE_VERSION=0.1.1
FROM scratch AS daffyne

FROM python:3.12-slim AS build
ARG EXTRA_INDEX_URL=""
ARG AR_TOKEN=""
ARG DIARY=""
ARG DAEDALUS_EXTRAS
ARG VERTEX
# No default: BuildKit fills TARGETARCH from --platform only when the ARG is declared bare.
# With `=amd64` the docker-container driver (what CI's setup-buildx uses) kept the default
# and the arm64 image shipped an amd64 litestream (release.yml's first dry run, 2026-11-28).
ARG TARGETARCH
# litestream, for the agents whose memory is replicated to object storage (the entrypoint
# runs it when MEMORY_REPLICA_BUCKET is set). Fetched and unpacked here so the final image
# carries the one binary and not the tarball beside it.
ADD https://github.com/benbjohnson/litestream/releases/download/v0.3.13/litestream-v0.3.13-linux-${TARGETARCH}.tar.gz /tmp/litestream.tar.gz
RUN tar -C /usr/local/bin -xzf /tmp/litestream.tar.gz litestream

COPY --from=techne / /src/techne
COPY --from=liminal / /src/liminal
COPY --from=daffyne / /src/daffyne
COPY . /src/daedalus
# google-cloud-aiplatform: litellm's vertex_ai/* routes import the vertexai
# SDK at call time — the platform's default model provider, so baked in here.
# An image that never routes to Vertex can drop it with --build-arg VERTEX= (about
# 200 MB), and drop the claude-code extra (about 410 MB, mostly the SDK's bundled
# CLI) with --build-arg DAEDALUS_EXTRAS=a2a,slack,aws. The engine imports the SDK
# lazily and replies with what's missing when a bundle asks for --engine claude-code.
# techne[vectors] (0.16.1 wave): resolve the vectors extra's dependency
# closure (sqlite-vec, numpy, fastembed/onnxruntime on py3.12) into wheels
# alongside everything else.
RUN if [ -f /src/techne/pyproject.toml ]; then TECHNE="tenish-techne[vectors] @ file:///src/techne"; else TECHNE="tenish-techne[vectors]>=0.19.1"; fi \
 && if [ -f /src/liminal/pyproject.toml ]; then LIMINAL="tenish-liminal @ file:///src/liminal"; else LIMINAL="tenish-liminal>=0.4.0"; fi \
 && if [ -z "$EXTRA_INDEX_URL" ] && { [ ! -f /src/techne/pyproject.toml ] || [ ! -f /src/liminal/pyproject.toml ]; }; then \
      echo "techne/liminal: pass --build-context for each, or --build-arg EXTRA_INDEX_URL=… (see the header)" >&2; exit 1; fi \
 && if [ -f /src/daffyne/pyproject.toml ]; then DAFFYNE="daffyne @ file:///src/daffyne"; elif [ -n "$DIARY" ]; then DAFFYNE="daffyne>=0.1.0"; else DAFFYNE=""; fi \
 && if [ -n "$AR_TOKEN" ]; then EXTRA_INDEX_URL="$(echo "$EXTRA_INDEX_URL" | sed "s#://#://oauth2accesstoken:${AR_TOKEN}@#")"; fi \
 && PIP_EXTRA_INDEX_URL="$EXTRA_INDEX_URL" pip wheel --wheel-dir /wheels "$TECHNE" "$LIMINAL" "/src/daedalus[$DAEDALUS_EXTRAS]" ${VERTEX:+"google-cloud-aiplatform>=1.38"} ${DAFFYNE:+"$DAFFYNE"}

FROM python:3.12-slim

RUN useradd --uid 10001 --create-home agent
# tini as PID 1 reaps orphans: exec.run's process-group kill can leave grandchildren
# reparented to PID 1, and daedalus doesn't wait on pids it didn't spawn.
# python:3.12-slim lags Debian's security updates (tenishai/gojira#46), so the OS packages
# are upgraded here. APT_REFRESH is the day on a release build: a new value makes this
# layer run again instead of coming out of the cache.
ARG APT_REFRESH=""
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
 && apt-get install -y --no-install-recommends tini && rm -rf /var/lib/apt/lists/*
# litestream used to be added by each agent's own Dockerfile; here once, so an agent image
# is the runtime and nothing else. The build stage fetched it (see above).
COPY --from=build /usr/local/bin/litestream /usr/local/bin/litestream
RUN litestream version   # build proof: a binary for the wrong architecture fails here, not in a pod

# The wheels are mounted for this one step, not copied: a COPY layer stays in the image
# even after a later `rm -rf /wheels` (it was 352 MB at 0.13.0).
ARG DAEDALUS_EXTRAS
ARG VERTEX
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-index --find-links=/wheels "tenish-daedalus[$DAEDALUS_EXTRAS]" "tenish-techne[vectors]" tenish-liminal ${VERTEX:+google-cloud-aiplatform} \
 && if ls /wheels/daffyne-*.whl >/dev/null 2>&1; then pip install --no-cache-dir --no-index --find-links=/wheels daffyne && python -c "import daffyne.techne_source"; fi
# Build proof: a stale cached techne wheel once shipped an image whose
# knowledge.py imported symbols its own database.py lacked -- every agent
# crashlooped at seed time. Fail the BUILD, not the fleet.
RUN python -c "import daedalus, techne; from techne.core.database import connect, like_escape; from techne.core import knowledge"
# the Claude Code engine (--engine claude-code), with its bundled CLI, when the extra is in
RUN case ",$DAEDALUS_EXTRAS," in *,claude-code,*) python -c "import claude_agent_sdk";; esac

RUN python -c "from techne.core.embeddings import backend_available; assert backend_available(), 'no embedding backend'"
# Version floor (0.19.1, matching pyproject.toml): techne may arrive as a named build context,
# which nothing else pins. TechneMemoryStore recalls and publishes through techne.api, new
# in 0.19.1 (#228); an older checkout passes every other proof here and fails the first recall.
RUN python -c "import techne, techne.api; v = tuple(int(x) for x in techne.__version__.split('.')[:3]); assert v >= (0, 19, 1), f'techne {techne.__version__} < 0.19.1, the floor in pyproject.toml: TechneMemoryStore needs techne.api'"

COPY docker/seeder.py /usr/local/bin/seeder.py
COPY docker/bundle_pull.py /usr/local/bin/bundle_pull.py
COPY docker/run.sh /usr/local/bin/run.sh
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/run.sh

ENV TECHNE_HOME=/techne
RUN mkdir -p /techne && chown agent:agent /techne
VOLUME /techne

USER agent
# Semantic recall: bake the embedding model into the image so a pod never
# reaches for the Hub (the seeder backfills with allow_download=False).
# Two things are deliberate here. The warm-up goes through techne's OWN
# loader, because techne hands fastembed an explicit cache_dir -- warming
# any other way (a bare TextEmbedding call was tried) lands the model
# where techne never looks. And it runs AFTER `USER agent`, because that
# cache_dir is Path.home()-relative -- warmed as root (also tried) it
# lands in /root/.cache while every pod resolves /home/agent/.cache.
RUN python -c "from techne.core.embeddings import _get_embedding_model; list(_get_embedding_model().embed(['warm the cache']))"
# Build proof: the baked model must load and embed WITHOUT a download -- a
# cold cache here would otherwise surface only as every pod silently
# serving FTS-only. A fresh interpreter, because the loader is a
# process-singleton and the warm-up's instance would mask a cold cache.
RUN python -c "from techne.core.embeddings import _get_embedding_model; list(_get_embedding_model(allow_download=False).embed(['build proof']))"
# Build proof for the Claude Code engine (issue 115): `import claude_agent_sdk` passes on a wheel
# with no bundled CLI (a platform with no matching wheel), which then fails at the first task.
# Run the CLI the SDK would use, as the user the pod runs as, so a missing or non-executable
# binary fails the BUILD. Only when the claude-code extra is in.
RUN case ",$DAEDALUS_EXTRAS," in *,claude-code,*) "$(python -c "import pathlib, claude_agent_sdk; print(pathlib.Path(claude_agent_sdk.__file__).parent / '_bundled' / 'claude')")" --version;; esac
EXPOSE 8080
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["/bundle"]
