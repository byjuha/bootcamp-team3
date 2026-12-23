#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [ -z "${CAMUS_HOME:-}" ]; then
 root="$PWD"
 while [ "$root" != / ] && [ ! -d "$root/camus_400_50_50" ]; do root="$(dirname "$root")"; done
 if [ "$root" = / ]; then echo 'C:/bootcamp 아래에 압축을 풀어주세요.'; exit 1; fi
 export CAMUS_HOME="$root"
fi
exec python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8506 --browser.gatherUsageStats false --server.headless true
