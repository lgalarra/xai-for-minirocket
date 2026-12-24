#!/bin/sh
# Start-up checks for the RocketLens container, then start the server.
# Fails fast with a clear message instead of failing halfway through a run.
set -eu

uid="$(id -u)"; gid="$(id -g)"
fail=0

check_writable() {
  dir="$1"; what="$2"
  if [ ! -d "$dir" ]; then
    echo "ERROR: $dir ($what) is missing. Is the volume mounted?" >&2; fail=1; return
  fi
  if ! ( : > "$dir/.rocketlens-write-test" ) 2>/dev/null; then
    owner="$(stat -c '%u:%g' "$dir")"
    echo "ERROR: $dir ($what) is not writable by the container user $uid:$gid (owned by $owner)." >&2
    echo "       Fix on the host:  sudo chown -R $uid:$gid <host folder mounted at $dir>" >&2
    echo "       or set UID/GID in .env to the owner of that folder." >&2
    fail=1; return
  fi
  rm -f "$dir/.rocketlens-write-test"
}

check_writable /app/output           "generated explanations"
check_writable /app/experiments/data "trained classifiers"

if [ ! -r /app/data ]; then
  echo "ERROR: /app/data is not readable by $uid:$gid." >&2; fail=1
fi

[ "$fail" -eq 0 ] || exit 1

if [ -z "$(ls -A /app/experiments/data 2>/dev/null)" ]; then
  echo "WARNING: experiments/data is empty: classifiers will be retrained on first use" >&2
  echo "         (slow, and results may differ from the ones computed elsewhere)." >&2
fi
if [ -z "$(ls -A /app/data 2>/dev/null)" ]; then
  echo "WARNING: data/ is empty: the cognitive-circles dataset will not be available." >&2
fi

exec "$@"
