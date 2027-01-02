# Exact GY24 snapshot reproduction

Requires Python 3 and an authorized local clone of GitMaxer/lane1beta with
published GY24 commit 858219b58c76d398a77ef3121601ad1201eab1a1, tree f78743b9b97b8cfe0634ee1330f7de56167233ed. The local experimental commit d1a23866a1e4b7d9763e5a573be59cdcf943da18 has the identical tree and appears in original result metadata. No network or writes
to any published branch are needed. The independently authorized HKB
Ultimate core (not redistributed here) must have SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998,
Git blob c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31.

Set absolute paths HKB_CORE, REPO, and this artifact directory ARTIFACTS.
Execute in a disposable location:

```sh
set -eu
BASE=858219b58c76d398a77ef3121601ad1201eab1a1
PKG=experiments/knowledge_core_unification/goa_yellow
WORK=$(mktemp -d)
gzip -dc "$ARTIFACTS/RESOURCE_HINT_CAP_GY24.patch.gz" > "$WORK/cap-only.patch"
git -C "$REPO" worktree add --detach "$WORK/checkout" "$BASE"
mkdir -p "$WORK/base" "$WORK/patched"
cp -R "$WORK/checkout/$PKG" "$WORK/base/goa_yellow"
printf '%s\n' "$BASE" > "$WORK/base/BASE_COMMIT.txt"
git -C "$WORK/checkout" apply --check "$WORK/cap-only.patch"
git -C "$WORK/checkout" apply "$WORK/cap-only.patch"
cp -R "$WORK/checkout/$PKG" "$WORK/patched/goa_yellow"
printf '%s\n' "$BASE" > "$WORK/patched/BASE_COMMIT.txt"
test "$(git -C "$WORK/checkout" rev-parse HEAD^{tree})" = f78743b9b97b8cfe0634ee1330f7de56167233ed
sha256sum "$HKB_CORE"
# The published serializer has explicit environment variables; this stress harness only imports canon.
export GOA_STRICT_BASE="$WORK/base" GOA_STRICT_FAST="$WORK/patched" GOA_U16_REFERENCE="$(dirname "$HKB_CORE")"
PYTHONHASHSEED=0 GOA_DISPATCH_STRESS_SNAPSHOT="$WORK/base" python "$ARTIFACTS/benchmark_dispatch_stress.py" --hkb-core "$HKB_CORE" --output "$WORK/base.json"
PYTHONHASHSEED=0 GOA_DISPATCH_STRESS_SNAPSHOT="$WORK/patched" python "$ARTIFACTS/benchmark_dispatch_stress.py" --hkb-core "$HKB_CORE" --output "$WORK/patched.json"
python "$ARTIFACTS/resource_hint_attack_repro.py" --base "$WORK/base" --patched "$WORK/patched" --hkb-core "$HKB_CORE" --output "$WORK/attack.json"
```

Source pins are in RESOURCE_HINT_CAP_SOURCE_PINS.json and the original result digests.
Benchmark script is **unchanged**: SHA256
4f54336da9cc8880ea31c0f012e635a699dec01f0574d161358098535199bd90.
It imports canon from the published strict_fast_parity.py. Its canon function is unchanged from the stored agent helper (only unused external path defaults and result path differ); the explicit variables above satisfy module initialization.
Frozen protocol refers to initial GY23 panel; exact final rerun is GY24,
as captured by supplied per-snapshot BASE_COMMIT.txt. Seed/caps unchanged. The two base-commit metadata strings may differ (same exact tree).
Expected canonical public-results digest on *both* snapshots:
a11e6169d2ce95638b0b7f330346bbc3098cc7d33018ecbd00dc04a1cb65fbf5.
Each has 9132 requests, no errors. Snapshot names in raw result may differ.

Attack script has separate portable source SHA; its only changes are
CLI snapshot/core/output arguments and pinned-core check. Original measured source SHA256
4f4d9c8ec7469209a4fae4761ec89ad1a63d89d8a1138bb99da249f666ee6515 is in the frozen raw attack JSON; use the portable script provided here.
Portable attack rerun matches original JSON except source_sha256. The portable raw JSON is also included. Check
baseline six positive reads/illegal grants, patched zero positive/zero
charged/effective logical cap, no shadow arm grants.
