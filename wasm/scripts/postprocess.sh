#!/usr/bin/env bash
# Trunk's post-build hook: compressed copies of a release build's code, for a
# server that sends them in place of the originals.
#
# The options are set here rather than on the shebang line: Linux hands
# everything after the interpreter to it as one argument, so `env` went
# looking for a program called "bash -xue".
set -euxo pipefail

if [ "${TRUNK_PROFILE:-}" = "release" ]; then
    gzip --best --keep --force "$TRUNK_STAGING_DIR"/*{.js,.wasm}
    brotli --best --keep --force "$TRUNK_STAGING_DIR"/*{.js,.wasm}
fi
