#!/usr/bin/env bash
# Trunk's post-build hook: compresses a release build's code.
#
# Not on the shebang line: Linux would pass "bash -euxo pipefail" as one argument.
set -euxo pipefail

if [ "${TRUNK_PROFILE:-}" = "release" ]; then
    # Without the "\\?\" that trunk begins a path with on Windows, which find doesn't know.
    find "${TRUNK_STAGING_DIR#'\\?\'}" -type f \( -name '*.js' -o -name '*.wasm' \) \
        -exec gzip --best --keep --force {} + \
        -exec brotli --best --keep --force {} +
fi
