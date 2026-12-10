#!/usr/bin/env bash
# Serve the site locally at http://localhost:${PORT:-8000} (the data is fetched, so file:// does not work).
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m http.server "${PORT:-8000}" --directory site
