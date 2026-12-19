#!/usr/bin/env bash
# Source inside the project's 910C container.
export PROTENIX_FLAGGEMS_ROOT=${PROTENIX_FLAGGEMS_ROOT:-/project/repos/Protenix/FlagGems-protenix/FlagGems-protenix}
export PYTHONPATH="$PROTENIX_FLAGGEMS_ROOT/src:${PROTENIX_MODEL_ROOT:-/project/repos/Protenix}:/project/env/protenix/lib/python3.11/site-packages:/project/env/source-legacy-deps"
# In common eager mode runner.flagos owns the default. Preserve explicit overrides.
if [[ ${PROTENIX_COMMON_EAGER:-0} != 1 ]]; then
    export PROTENIX_FLAGGEMS=${PROTENIX_FLAGGEMS:-torch_npu}
fi
export PROTENIX_FLAGGEMS_STACK=source
