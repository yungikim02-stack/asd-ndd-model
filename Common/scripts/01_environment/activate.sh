#!/usr/bin/env bash
# Usage: source Common/scripts/01_environment/activate.sh [analysis|models]
_asd_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
_asd_environment="${1:-analysis}"
if [[ "$_asd_environment" != analysis && "$_asd_environment" != models ]]; then
  echo 'Environment must be analysis or models.' >&2
  return 2 2>/dev/null || exit 2
fi
if [[ ! -x "$_asd_project_dir/.envs/$_asd_environment/bin/python" ]]; then
  echo "Missing environment: $_asd_environment. Run bash Common/scripts/01_environment/bootstrap.sh $_asd_environment." >&2
  return 1 2>/dev/null || exit 1
fi
if [[ "$_asd_environment" == analysis ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" ]] && declare -F deactivate >/dev/null; then
    deactivate
  fi
  # An editor can inherit a venv's PATH/markers without its deactivate function.
  # Re-activating an already active conda environment does not remove that PATH.
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    _asd_venv_bin="${VIRTUAL_ENV%/}/bin"
    _asd_remaining_path="${PATH}:"
    _asd_clean_path=""
    _asd_separator=""
    while [[ "$_asd_remaining_path" == *:* ]]; do
      _asd_path_entry="${_asd_remaining_path%%:*}"
      _asd_remaining_path="${_asd_remaining_path#*:}"
      if [[ "$_asd_path_entry" != "$_asd_venv_bin" ]]; then
        _asd_clean_path+="${_asd_separator}${_asd_path_entry}"
        _asd_separator=:
      fi
    done
    export PATH="$_asd_clean_path"
    unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT
    unset _asd_venv_bin _asd_remaining_path _asd_clean_path _asd_separator _asd_path_entry
  fi
  if ! _asd_conda_hook="$(conda shell.bash hook)"; then
    echo 'Could not initialize conda. Check the conda installation.' >&2
    unset _asd_project_dir _asd_environment _asd_conda_hook
    return 1 2>/dev/null || exit 1
  fi
  eval "$_asd_conda_hook"
  unset _asd_conda_hook
  if ! conda activate "$_asd_project_dir/.envs/analysis"; then
    unset _asd_project_dir _asd_environment
    return 1 2>/dev/null || exit 1
  fi
else
  source "$_asd_project_dir/.envs/models/bin/activate"
fi
_asd_python_bin="$_asd_project_dir/.envs/$_asd_environment/bin"
if [[ "${PATH%%:*}" != "$_asd_python_bin" ]]; then
  export PATH="$_asd_python_bin:$PATH"
fi
hash -r
unset _asd_python_bin
export ASD_NDD_ROOT="$_asd_project_dir"
export PYTHONPATH="$_asd_project_dir/Common/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMBA_NUM_THREADS=4
export HF_HOME="$_asd_project_dir/Common/.cache/huggingface"
export NUMBA_CACHE_DIR="$_asd_project_dir/Common/.cache/numba"
# biolord uses PyTorch; keep its auxiliary JAX dependencies on CPU.
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JUPYTER_PATH="$_asd_project_dir/.envs/analysis/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"
unset _asd_project_dir _asd_environment
