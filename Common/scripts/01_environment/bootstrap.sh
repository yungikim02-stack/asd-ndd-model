#!/usr/bin/env bash
set -euo pipefail
asd_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$asd_project_dir"
asd_target="${1:-analysis}"
case "$asd_target" in
  analysis)
    if [[ ! -x .envs/analysis/bin/python ]]; then
      conda create --prefix "$asd_project_dir/.envs/analysis" python=3.10 pip -y
    fi
    asd_requirements=Common/envs/analysis.in
    [[ ! -f Common/envs/analysis.lock.txt ]] || asd_requirements=Common/envs/analysis.lock.txt
    .envs/analysis/bin/python -m pip install --no-cache-dir -r "$asd_requirements"
    .envs/analysis/bin/python -m pip check
    ;;
  models)
    [[ -x .envs/analysis/bin/python ]] || { echo 'Install analysis first.' >&2; exit 1; }
    [[ -x .envs/models/bin/python ]] || .envs/analysis/bin/python -m venv .envs/models
    .envs/models/bin/python -m pip install --no-cache-dir --upgrade pip
    asd_requirements=LLM_pilot/envs/models.in
    [[ ! -f LLM_pilot/envs/models.lock.txt ]] || asd_requirements=LLM_pilot/envs/models.lock.txt
    .envs/models/bin/python -m pip install --no-cache-dir -r "$asd_requirements"
    .envs/models/bin/python -m pip install --no-cache-dir --no-deps -e LLM_pilot/models/LangCell/geneformer_001 -e LLM_pilot/models/biolord
    .envs/models/bin/python -m pip check
    ;;
  *) echo 'Usage: bash Common/scripts/01_environment/bootstrap.sh [analysis|models]' >&2; exit 2 ;;
esac
