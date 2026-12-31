#!/usr/bin/env bash
# Caller chooses a new, empty temporary directory. No branch or native file changes.
set -euo pipefail
out=${1:?usage: prepare_shared_sources.sh EMPTY_DIRECTORY}
[[ -d "$out" && -z "$(ls -A "$out")" ]] || { echo 'empty existing output directory required' >&2; exit 1; }
root=$(git rev-parse --show-toplevel)
pin=7f2f63349d0a348148ecf42826e6daf2cab6f6e3
legacy=f8f70e2e9b00b5addeff2a4825ceecb50cb0393b
base=experiments/knowledge_core_unification
# Commit must already be fetched explicitly; this script never fetches or pushes.
for f in relation_panel/panel.py relation_fact_proposal/proposal.py relation_edge_index/edge_index.py fact_trace_bank/trace_bank.py; do
  git -C "$root" show "$pin:$base/$f" > "$out/${f##*/}"
done
for f in pole_reader/reader.py native_pilot/role_source_panel.py; do
  git -C "$root" show "$legacy:$base/$f" > "$out/${f##*/}"
done
