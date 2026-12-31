# HMT7 UKC native smoke: independent historical/source admission audit

CI [53020355768 / 164171770066](https://github.com/GitMaxer/lane1beta/actions/runs/53020355768/job/164171770066) runs five historical source-locked cohorts against a changed live runtime. Their old gate correctly refuses it; a flat-file historical checkout is insufficient because `runtime_source_sha256()` hashes **every** Python file in ziwago.

Independent exact comparison, without editing a single test or runtime source byte:

| Suite | historical 233-file source | HMT7 unchanged consumer |
|---|---:|---:|
| blue04-native-credit | 8/8 | 2/8 |
| source-margin-credit | 6/6 | 4/6 |
| purple-p27-wave4 | 6/6 | 1/6 |
| blue-hardened-credit | 10/10 | 2/10 |
| blue-phase-credit | 2/2 | 1/2 |
| Total | **32/32** | **10/32**, 22 source-gate refusals |

Historical commit `14e178835ac089624a72da50562501dbbfc0e0ff`, runtime `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. HMT7 `d07964765cabd72ce23a1c83b70010fa97568e06`, runtime `682fec6b5cbcf68491b84166a13e43f562bad154f22b6500392ebf67a77c1c44` (245 files). 455 research Python files from conservative suite/dependency directory closure are exact same Git blobs; the historical `smoke.py` is unchanged. Current source delta: 12 additive optional native modules and a 12-line lazy opt-in import/method in SDR. The archive flat witness `68afe63b`/65a3d70f… is a distinct proof, not the approved 233-file runtime.

## Recommended future CI design, no workflow edit in this audit

1. **Historical replay (required):** checkout/archive the full immutable old commit into a separate root. Verify canonical runtime digest, all relevant consumer source bytes, exact historical flat fixture when required, source test counts 8+6+6+10+2, and import origins. Use one process per suite with that root first in PYTHONPATH; never mix the live native package with historical source. Preserve existing other native suites on current source. No source-gate edit, no skipping, no `continue-on-error`, no green-by-default label.
2. **New current-source opt-in candidate job:** explicitly pin the exact candidate commit/tree, source inventory, current digest, environment (Python/Torch/NumPy/SciPy CPU versions), approved consumer bytes and exact writer method SHA. Assert actual runtime digest and module origins before any candidate test. Use a scoped detached test harness that binds *expected* candidate pin only in that process (old constant must first equal its original exact pin), not a replacement hash function or disabled check. Keep old source assertions, writer seams, rollback/thread/task/receipt checks intact. Record every scoped binding and restored value. Run all same 32 cases, independent matched current/native default trajectory and HMT-specific parity, then independently gate actual physiological/generative benefit. Deny next-source drift until an explicitly new qualification record; no historical archive claim or production commit permission follows from a candidate pass.
3. **Required status semantics:** historical receipt and current-source receipt distinct. An unchanged old consumer failing on the current source is expected safe refusal, not successful current qualification; a pinned old-source pass is not proof of current source. Only an independently reviewed candidate can satisfy the new current lane. Official existing jobs remain as-is until maintainer deliberately decides this split.

The source inventory covers Python modules in named conservative dependency directories, not OS/BLAS/Torch binaries or all external assets; no universal runtime-equivalence inference. Exact old/current suites were executed in separate local roots and the result JSON holds all 455 old/current blob comparisons. No workflow/source hash updates or publication performed.
