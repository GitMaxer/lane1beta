# V22 portable repository package

Intended repository location: experiments/knowledge_core_unification/blue_hmce_engineering/v22_rolefacts/. All 16 original preregistered files are byte-identical; verify SHA256SUMS. launch_portable.sh is an additive invocation convenience, not a change to the original experiment. It locates the enclosing project by ziwago and experiments/knowledge_core_unification directories. Exact donor helper and runtime/asset hashes still enforced by frozen code, regardless of checkout name. If the source tree/runtime no longer match: point BLUE_CHECKOUT and RUNTIME_CHECKOUT to the exact pinned checkouts; do not lower or bypass pin checks.

Set LANE1_PYTHON to the existing CPU environment with native runtime dependencies, LANE1_ASSETS to root containing exact data/gpt2/vocab.json and merges.txt. Run:

    sha256sum -c SHA256SUMS
    ./launch_portable.sh --verify-only
    ./launch_portable.sh --tests
    LANE1_ASSETS=/path/to/assets ./launch_portable.sh --preflight --out preflight-reproduced.json
    # native execution ONLY after explicit owner slot and exact donor resource guard
    LANE1_ASSETS=/path/to/assets ./launch_portable.sh --seed 4073 --out raw-4073.jsonl
    LANE1_ASSETS=/path/to/assets ./launch_portable.sh --audit raw-4073.jsonl --vocab /path/to/assets/data/gpt2/vocab.json --out audit-4073.json

The original launch.sh is retained unchanged for the original sibling-checkout execution environment. See frozen V22 preregistration for source/teacher mirror hypotheses, donor source and native runtime pins, strict acquisition criteria and guard. No native run exists at package preparation, and component checks are not acquisition evidence.
