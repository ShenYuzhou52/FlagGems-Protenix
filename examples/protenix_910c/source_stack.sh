#!/usr/bin/env bash
# Source from the checkout or pass both roots when installing this file separately.
_protenix_source_stack() {
    local checkout model project path extra=
    checkout=${PROTENIX_FLAGGEMS_ROOT:-$(dirname "${BASH_SOURCE[0]}")/../..}
    model=${PROTENIX_MODEL_ROOT:-$checkout/../Protenix}
    if [[ ! -f "$checkout/src/flag_gems/__init__.py" || ! -f "$model/runner/flagos.py" ]]; then
        echo "Expected FlagGems under $checkout/src and a patched Protenix under $model." >&2
        echo "Set PROTENIX_FLAGGEMS_ROOT and PROTENIX_MODEL_ROOT to the checkout roots." >&2
        return 1
    fi
    PROTENIX_FLAGGEMS_ROOT=$(cd "$checkout" && pwd -P) || return 1
    PROTENIX_MODEL_ROOT=$(cd "$model" && pwd -P) || return 1
    export PROTENIX_FLAGGEMS_ROOT PROTENIX_MODEL_ROOT
    project=${PROTENIX_PROJECT_ROOT:-/project}
    for path in "$project/env/protenix/lib/python3.11/site-packages" "$project/env/source-legacy-deps"; do
        [[ ! -d "$path" ]] || extra="$extra:$path"
    done
    export PYTHONPATH="$PROTENIX_FLAGGEMS_ROOT/src:$PROTENIX_MODEL_ROOT$extra${PYTHONPATH:+:$PYTHONPATH}"
    # In common eager mode runner.flagos owns the default. Preserve explicit overrides.
    if [[ ${PROTENIX_COMMON_EAGER:-0} != 1 ]]; then
        export PROTENIX_FLAGGEMS=${PROTENIX_FLAGGEMS:-torch_npu}
    fi
    export PROTENIX_FLAGGEMS_STACK=source
}
_protenix_source_stack || { unset -f _protenix_source_stack; return 1; }
unset -f _protenix_source_stack
