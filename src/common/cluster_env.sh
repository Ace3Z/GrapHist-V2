# Shared path resolution for the runner scripts. Sourced, never executed.
#
# Every location the scripts need is resolved through here so that no path is
# baked into an individual script. The defaults are the values the published
# results were produced with, so a rerun on the original cluster reproduces them
# untouched; anywhere else, each fallback announces itself with [WARN] so a run
# is never silently pointed at a machine it is not on.
#
# Usage, from any script two levels below the repo root (src/train, src/data, ...):
#
#     REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
#     source "${REPO_ROOT}/src/common/cluster_env.sh"
#     default_path DATA_ROOT /path/to/data/TCGA/BRCA
#
# Override any of them from the environment:
#
#     DATA_ROOT=/my/data STUDENT_ROOT=/my/work bash src/train/run_pretrain_gineconv.sh

# default_path VAR DEFAULT
# Export VAR=DEFAULT when VAR is unset or empty, warning that a fallback was
# taken. An explicit override is left alone and stays silent.
default_path() {
    local var="$1" def="$2"
    if [ -z "${!var:-}" ]; then
        printf '[WARN] %s not set, falling back to %s\n' "$var" "$def" >&2
        export "${var}=${def}"
    fi
}

# Stop with a readable message when an input is missing, instead of letting the
# Python step fail several frames deep on a path the caller never set.
require_inputs() {
    local what="$1"; shift
    local missing=0 p
    for p in "$@"; do
        if [ ! -e "$p" ]; then
            printf '[ERROR] %s: missing %s\n' "${what}" "$p" >&2
            missing=1
        fi
    done
    if [ "${missing}" -ne 0 ]; then
        printf '        Set DATA_HOME/DATA_ROOT/STUDENT_ROOT to your copy of the data.\n' >&2
        return 1
    fi
}

# activate_conda_env [ENV_NAME]
# Activate the requested conda environment (default: $CONDA_ENV, else graphist).
# `conda activate` needs the shell function that conda.sh defines, so a conda
# binary on PATH is not sufficient on its own -- but it does tell us where the
# install lives, which is how the profile script is located without hardcoding.
activate_conda_env() {
    local env_name="${1:-${CONDA_ENV:-graphist}}"
    if [ -z "${CONDA_SH:-}" ]; then
        # A non-interactive shell (ssh host 'cmd', cron, a batch job) does not run
        # the login profile, so conda is usually not on PATH even when installed.
        # Ask conda first if it is reachable, then look where it normally lives.
        if command -v conda >/dev/null 2>&1; then
            CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
        else
            local c
            for c in "${CONDA_EXE:+$(dirname "$(dirname "${CONDA_EXE}")")}" \
                     "${CONDA_PREFIX:-}" "${HOME}/miniconda3" "${HOME}/anaconda3" \
                     "${HOME}/miniforge3" "${HOME}/mambaforge" \
                     /opt/conda /usr/local/miniconda3; do
                [ -n "${c}" ] && [ -f "${c}/etc/profile.d/conda.sh" ] && {
                    CONDA_SH="${c}/etc/profile.d/conda.sh"; break; }
            done
        fi
    fi
    default_path CONDA_SH /path/to/conda/etc/profile.d/conda.sh
    if [ ! -f "${CONDA_SH}" ]; then
        printf '[ERROR] conda profile not found at %s -- set CONDA_SH to your conda.sh\n' "${CONDA_SH}" >&2
        return 1
    fi
    # shellcheck disable=SC1090
    source "${CONDA_SH}"
    conda activate "${env_name}" || {
        printf '[ERROR] could not activate conda env %s\n' "${env_name}" >&2
        return 1
    }
}

# Callers set REPO_ROOT before sourcing. Recover it from this file's own location
# rather than letting an unset value silently build paths at the filesystem root.
if [ -z "${REPO_ROOT:-}" ]; then
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    printf '[WARN] REPO_ROOT not set before sourcing cluster_env.sh, using %s\n' "$REPO_ROOT" >&2
fi

# CuPy compiles kernels into this directory at import time. The upstream default
# is under $HOME, which is not writable on the cluster nodes; keeping it inside
# the repo is writable everywhere. This is a deliberate default rather than a
# fallback to another machine -- it is correct anywhere, so it stays silent, and
# it is purely a cache, so relocating it changes no result.
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-${REPO_ROOT}/.cupy_cache}"

# select_model [NAME]
#
# Sets the checkpoint, the embedding namespace and every load-critical
# architecture flag together, because they are not independent: a checkpoint
# loads only against the architecture it was trained with, and picking one
# without the other either aborts on a shape mismatch or, worse, silently
# produces embeddings from a different model.
#
# Three pretraining runs exist. They are NOT interchangeable:
#
#   vicreg_full        The released model, published as graphist_v2.pt. GraphMAE
#                      plus a VICReg variance/covariance term, which mitigates
#                      the dimensional collapse (pca_1 0.17, effective dim 11.9,
#                      logged at epoch 90). Fills the "GrapHist++" rows.
#   ln_minstd_distw    Same architecture, no VICReg, so its checkpoint (best
#                      validation loss, a late epoch) is dimensionally collapsed
#                      (pca_1 0.50, effective dim below 4 at the end of training).
#                      Fills the "GrapHist++ w/o VICReg" rows; keep for that
#                      comparison.
#   gineconv_pretrain  An earlier run with a DIFFERENT architecture (no encoder
#                      norm, no input flooring or clipping, distance fed into the
#                      edge projection). It backs no published number.
#
# VICReg is loss-only, so vicreg_full and ln_minstd_distw share an architecture
# and an inference profile; only the weights differ.
#
# Override any single value by exporting it before the call, e.g.
#   MODEL=ln_minstd_distw bash src/train/run_generate_embs.sh
#   CHECKPOINT=/my/own.pt bash src/train/run_generate_embs.sh
select_model() {
    local name="${1:-${MODEL:-vicreg_full}}"
    local ckpt_dir arch_norm arch_min_std arch_clip arch_dist_proj

    case "${name}" in
        vicreg_full)
            ckpt_dir=gineconv_vicreg_full
            arch_norm=layer; arch_min_std=0.01; arch_clip=10; arch_dist_proj=False ;;
        ln_minstd_distw)
            ckpt_dir=gineconv_pretrain_ln_minstd_distw
            arch_norm=layer; arch_min_std=0.01; arch_clip=10; arch_dist_proj=False ;;
        gineconv_pretrain)
            ckpt_dir=gineconv_pretrain
            arch_norm=none;  arch_min_std=0.0;  arch_clip=0.0; arch_dist_proj=True ;;
        *)
            printf '[ERROR] unknown MODEL=%s (expected vicreg_full, ln_minstd_distw or gineconv_pretrain)\n' \
                "${name}" >&2
            return 1 ;;
    esac

    MODEL_NAME="${name}"
    EMB_TAG="${EMB_TAG:-${name}}"
    CHECKPOINT="${CHECKPOINT:-${STUDENT_ROOT}/checkpoints/${ckpt_dir}/${ckpt_dir}_checkpoint.pt}"
    ENCODER_NORM="${ENCODER_NORM:-${arch_norm}}"
    INPUT_NORM="${INPUT_NORM:-none}"
    NORMALIZE_INPUT="${NORMALIZE_INPUT:-True}"
    INPUT_MIN_STD="${INPUT_MIN_STD:-${arch_min_std}}"
    INPUT_CLIP="${INPUT_CLIP:-${arch_clip}}"
    EDGE_DISTANCE_IN_PROJ="${EDGE_DISTANCE_IN_PROJ:-${arch_dist_proj}}"
    export MODEL_NAME EMB_TAG CHECKPOINT ENCODER_NORM INPUT_NORM NORMALIZE_INPUT \
           INPUT_MIN_STD INPUT_CLIP EDGE_DISTANCE_IN_PROJ

    if [ "${name}" = "gineconv_pretrain" ]; then
        printf '[WARN] MODEL=gineconv_pretrain is the earlier run and backs no published result.\n' >&2
    fi
}
