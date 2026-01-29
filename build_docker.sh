#\!/bin/bash
NAMESPACE="${1:-codebase_b527_app}"
docker build -t "$NAMESPACE" .