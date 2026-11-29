#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == "--skip-encoders" ]]; then skip=1; else skip=0; fi
dest=QiYao-M-SP500-ModalitySweep
if [[ -e "$dest" ]]; then
  echo "$dest already exists; use a fresh directory" >&2
  exit 1
fi
if command -v sha256sum >/dev/null; then cs=(sha256sum); else cs=(shasum -a 256); fi
if [[ "$skip" == 1 ]]; then
  head -n 1 SHA256SUMS | "${cs[@]}" -c -
else
  "${cs[@]}" -c SHA256SUMS
fi
tar -xzf SP500-ModalitySweep.tar.gz
if [[ "$skip" == 0 ]]; then
  cat encoders.tar.gz.part-aa encoders.tar.gz.part-ab | tar -xzf - -C "$dest"
fi
printf 'Ready: %s/%s\n' "$PWD" "$dest"
