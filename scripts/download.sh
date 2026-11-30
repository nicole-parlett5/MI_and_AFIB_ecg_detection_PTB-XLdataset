#!/usr/bin/env bash
# Download PTB-XL v1.0.3 into data/ptb-xl/, 100 Hz records only (records500/ skipped).
# Prefers the AWS CLI (pip install awscli); falls back to wget.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=data/ptb-xl
mkdir -p "$DEST"

if command -v aws >/dev/null 2>&1; then
  aws s3 sync --no-sign-request s3://physionet-open/ptb-xl/1.0.3/ "$DEST/" --exclude "records500/*"
elif command -v wget >/dev/null 2>&1; then
  # -nH --cut-dirs=3 drops physionet.org/files/ptb-xl/1.0.3/ from local paths;
  # -X skips the 500 Hz directory.
  wget -r -N -c -np -nH --cut-dirs=3 -P "$DEST" \
       -X /files/ptb-xl/1.0.3/records500 \
       https://physionet.org/files/ptb-xl/1.0.3/
else
  echo "error: need either the AWS CLI (pip install awscli) or wget" >&2
  exit 1
fi

for f in ptbxl_database.csv scp_statements.csv records100; do
  [ -e "$DEST/$f" ] || { echo "error: $DEST/$f missing after download" >&2; exit 1; }
done
echo "PTB-XL 1.0.3 (100 Hz) ready in $DEST"
