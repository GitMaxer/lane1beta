# P86 reproduction

Python3 + NumPy, exact P61 and P72 published folders. No Torch, model, source runtime writes or GPU. Packet manifests and frozen event catalog pin are checked. Normal verification from the published catalog extracts all actual compact frames and compares existing typed path descriptors:

    export OPENBLAS_NUM_THREADS=1
    export P61=/path/to/purple_relative_chronology_v61
    export P72=/path/to/purple_relative_chronology_v72
    python bridge.py "$P61" "$P72" --catalog catalog.json --out replay.json
    gzip -dc result.json.gz | cmp replay.json -
    python -m unittest -v test_bridge
    sha256sum -c SHA256SUMS

Optional independently reconstruct the event catalog from the retained full native streams (exact SHA256 pinned by P61/P72), with both native files available:

    python bridge.py "$P61" "$P72" --native61 "$NATIVE61" --native72 "$NATIVE72" --catalog replay_catalog.json --out rebuild.json
    cmp replay_catalog.json catalog.json
    gzip -dc result.json.gz | cmp rebuild.json -

The compact-only route verifies the immutable original native source extraction catalog SHA, not full source observation receipt bytes which remain in original raw streams. Do not equate exact persisted hashes with live event authentication. Current live writer permission and source registry epoch are missing by design. No active runtime import except the exact pure P61 relative-path descriptor implementation after manifest verification.
