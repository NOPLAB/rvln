#!/usr/bin/env bash
#SBATCH --partition=main
#SBATCH --job-name=navila-episode-smoke
#SBATCH --exclude=mechanigaharakizashi
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:08:00

set -euo pipefail
listing=$(nvidia-smi -L)
printf 'job=%s node=%s CUDA_VISIBLE_DEVICES=%s\n%s\n' \
  "$SLURM_JOB_ID" "$(hostname)" "${CUDA_VISIBLE_DEVICES:-unset}" "$listing"
[[ $listing != *$'\n'* && $listing == GPU\ 0:* && $listing != *'RTX PRO 6000'* ]]

repo=${NAVILA_RVLN_DIR:?set the RVLN checkout path}
navila=${NAVILA_UPSTREAM_DIR:?set the patched NaVILA checkout path}
head=$(git -C "$repo" rev-parse HEAD)
[[ $head == "${NAVILA_EXPECTED_HEAD:?pin the RVLN commit}" ]]
git -C "$repo" diff --quiet HEAD -- src/rvln_remote bench/scripts bench/patches
printf 'rvln_head=%s\n' "$head"
upstream=$(git -C "$navila" rev-parse HEAD)
[[ $upstream == 76b98f233dd0fff05dfcd69435eec6740febff9d ]]
patch=$repo/bench/patches/navila-optional-intern-flash.patch
intern=llava/model/multimodal_encoder/intern/modeling_intern_vit.py
[[ $(git -C "$navila" status --porcelain --untracked-files=no) == " M $intern" ]]
# Rebuild from the pinned Git blob so extra edits in InternViT cannot pass.
(
  expected=$(mktemp -d)
  trap 'find "$expected" -delete' EXIT
  mkdir -p "$expected/$(dirname "$intern")"
  git -C "$navila" show "$upstream:$intern" > "$expected/$intern"
  git -C "$expected" init --quiet
  git -C "$expected" apply --unidiff-zero < "$patch"
  if ! cmp -s "$expected/$intern" "$navila/$intern"; then
    printf '%s\n' 'InternViT differs from pinned NaVILA with the expected patch applied' >&2
    exit 1
  fi
)
printf 'navila_head=%s patch_sha256=%s\n' "$upstream" "$(sha256sum < "$patch" | cut -d ' ' -f 1)"

export PYTHONPATH="$repo/src/rvln_remote:$navila:${NAVILA_RUNTIME_PATH:?set runtime dependencies}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1
exec "${NAVILA_PYTHON:?set the runtime Python}" "$repo/bench/scripts/validate_navila_gpu.py" \
  "${NAVILA_CHECKPOINT:?set the local checkpoint directory}" \
  "${NAVILA_INPUTS:?set the local evaluation image directory}"
