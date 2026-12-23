# Shared setup for the experiment runners. Sourced, never executed.
#
# Every runner in this directory resolves its own location, activates the project
# environment and takes each input directory from a variable with a documented
# default. Nothing is hardcoded to one machine: point RESULTS_ROOT at your copy of
# the result bundles and the rest follows.
#
#   RESULTS_ROOT   the bundles that hold the inputs and the published outputs
#   OUT_ROOT       where reruns write (never inside RESULTS_ROOT, so a rerun
#                  cannot overwrite the published numbers)
#   CONDA_ENV      environment to activate (default: the project env)
#   DRY_RUN=1      resolve and report everything, run nothing
#
# Usage from any script in experiments/:
#     source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT

# shellcheck disable=SC1091
source "${REPO_ROOT}/src/common/cluster_env.sh"

DRY_RUN="${DRY_RUN:-0}"

# need_dir VAR DEFAULT DESCRIPTION
# Resolve an input directory. Falls back with [WARN] like the rest of the repo,
# then fails loudly if the result does not exist, because every experiment here
# reads real data and a missing input should stop the run rather than surface as
# an empty result set.
need_dir() {
    local var="$1" def="$2" what="$3"
    default_path "$var" "$def"
    local val="${!var}"
    if [ ! -e "$val" ]; then
        printf '[ERROR] %s not found: %s\n' "$what" "$val" >&2
        printf '        set %s to your copy.\n' "$var" >&2
        return 1
    fi
    printf '  %-16s %s\n' "$var" "$val"
}

# run <label> <command...>
# Echo the command, then run it unless DRY_RUN=1. Keeping this in one place means
# every runner reports exactly what it would execute.
#
# The exit status is propagated, and a failure is reported on stderr with the
# label, so a step that dies cannot be mistaken for one that worked. Callers that
# must not continue past a failure should use `run ... || exit 1`.
run() {
    local label="$1"; shift
    echo
    echo ">>> ${label}"
    printf '    %q ' "$@"; echo
    if [ "${DRY_RUN}" = "1" ]; then
        echo "    [DRY_RUN] not executed"
        return 0
    fi
    # Capture the status directly. Reading $? after `if cmd; then ...; fi` gives
    # the status of the if-statement, which is 0 when the condition failed and
    # there is no else branch, so a failure would be reported as success.
    local rc=0
    "$@" || rc=$?
    if [ "${rc}" -ne 0 ]; then
        printf '[ERROR] step failed (exit %s): %s\n' "${rc}" "${label}" >&2
    fi
    return "${rc}"
}

# The environment has to be usable before anything else is attempted, otherwise
# every step fails one at a time with a confusing "command not found".
require_env() {
    [ "${DRY_RUN}" = "1" ] && return 0
    activate_conda_env || {
        printf '[ERROR] no usable environment; set CONDA_ENV / CONDA_SH.\n' >&2
        exit 1
    }
    command -v "${PY:-python}" >/dev/null 2>&1 || {
        printf '[ERROR] %s not on PATH after activating the environment.\n' "${PY:-python}" >&2
        exit 1
    }
}

# Bundles ship both the inputs and the published outputs; reruns go elsewhere.
default_path RESULTS_ROOT "${HOME}/uni/mp_final_results"
default_path OUT_ROOT     "${HOME}/uni/graphist_repro"

banner() {
    echo "================================================================"
    echo " $1"
    echo "================================================================"
    echo "  REPO_ROOT        ${REPO_ROOT}"
    echo "  RESULTS_ROOT     ${RESULTS_ROOT}"
    echo "  OUT_ROOT         ${OUT_ROOT}"
    if [ "${DRY_RUN}" = "1" ]; then
        echo "  MODE             DRY_RUN (nothing will execute)"
    fi
}
