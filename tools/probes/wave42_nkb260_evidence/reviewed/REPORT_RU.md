# Wave42 — независимая проверка текущего NKB-3 package (260 Python-файлов)

**Статус:** отдельно созданный локальный candidate; не production admission. Исторический CRITICALITY record и исходные guards не менялись. Вместо старого source guard генерируется собственный непроизводственный namespace с exact native package, MoE source и helper byte pins.

## Exact source

- Historical source: `e21f0cb24a883749340c5f1c8e00e31f7bf3786c`, 233 py, digest `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`.
- Reviewed HMT12 precursor: 255 py digest `c552b51f72cddeea9dc138a78330bb80e9d08592b31a163bc1280a269c83d743`. `HMT12_SOURCE_REVIEW.json` exact prior candidate manifest; no edits to historical qualification.
- NKB260 current exact runtime at `multidimensional@3cc645e23753860629d31004186017ea1bd9859e` and initial Blue `77617753dcd4e12039daa8ad539efbce7f9a432d`; 260 py, digest `962bc6c956a7f72d25c665b2229df1174fdc519860b8e6269ba96ea76beb2029`; native Git tree `429759d639e5603579de767423b84b013635c527`.
- Relative HMT12: five added native knowledge modules, only two modified files `cortex/moe_cortex.py`, `organism/flat.py`. Local script exact AST normalization checks that subtracting _only_ the opt-in port import/afferent call and Flat port import/session method/with-window/finish code leaves previous modules AST-identical. No session: existing `knowledge_window` yields None, `local_afferent` returns identical x absent window. All seven exact source deltas listed in `LOCAL_NKB260_CANDIDATE.json`; actual generated consumer/module pin changes in `NKB260_OUTPUT_PINS.json`. No native source rewritten. Old records deliberately refuse current.
- Python 3.12.16 / PyTorch 2.16.0 CPU single-thread. Exact GPT2 public BPE assets; no private checkpoint, no GPU, no production or semantic learning result.

## Completed local evidence

- Five source-bound consumer suites **32/32** (same suites on exact historical 32/32), six original physical Wave42 modules **39/39 PASS** in local candidate (only namespace substitution of copied historical tests; source qualification tests remain historical).
- Original executable audits: factorized dynamics/settlement, recorded/compiled projections with six actual public panels, delayed credit, matched delayed learning adaptive-panel. Exact non-timing parity against historical; for the changed MoE source pin, allow only its explicit expected OLD→NEW SHA field in `qualification_sha256`, `native_source_sha256`, `source` (never arbitrary hash exclusions). `COMPARISON.json` stores exact counts. Full matched qualification 12 panels /576 visits; no result declared before complete evidence.
- Direct fresh public owner cross-source `physical_receipts.py` captures ordered actual Mesh frame/input/owner endpoint hashes for 6 panels, 48 ticks, actual sensory ZoneEventFrames and presentation outputs, exact full export before/after hashes. All entire JSON receipts byte-identical to historical and HMT12, SHA256 `424aacd82d149a5713a03815dddbe1ade2bccf54ce4ee6728b64e626415ee24f`. Only wall-clock `latency_ms` removed from free output hashing. No scientific advantage asserted, default transport session absent in these panels.

## Replication

Establish existing HMT12 exact candidate checkout from reviewed consumer inputs using the original `hmt12_source_candidate` generator as documented in its own report; copy exact historical focused tests/fixtures/training inputs (see `TEST_INPUT_PINS.json` in HMT12 evidence). The local `prepare_260_candidate.py` here was invoked in a working tree with `hmt12-candidate` and `hmt12-current` directories adjacent to script, and exact current `ci-shared-sparse` directory in their parent. It verifies source deltas/AST and creates a separate `nkb260-candidate` directory, no modifications to prior candidate. This is intentionally local audit tooling and not an admission template.

In new candidate root, `NS=zano_research_nkb260_audit_candidate`; historical exact root uses `NS=zano_research_criticality_b0481df`. Set `PYTHONPATH=$PWD:$PWD/tests`, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`. For candidate run `python -m pytest -q tests/test_zano_*.py`; five exact credit suites through existing pinned reproduce_hmt12_review.suite() with candidate root passed, using temporary source consumer copies with the four known old-package markers updated to current package. Then run six original executable audits in each root:

```bash
python -m tools.probes.$NS.audit_factorized_dynamics
python -m tools.probes.$NS.audit_factorized_settlement
python -m tools.probes.$NS.audit_recorded_projection --assets "$ASSETS"
python -m tools.probes.$NS.audit_compiled_recorded_projection --assets "$ASSETS"
python -m tools.probes.$NS.delayed_credit
python -m tools.probes.$NS.matched_delayed_learning --adaptive-panel
PYTHONPATH="$PWD" python /path/to/evidence/physical_receipts.py --namespace "$NS" --assets "$ASSETS" --out /tmp/$NS-public.json
```

`verify_receipts.py` checks complete artifact manifest and explicit timing/source identity filters. No standalone executable metaplasticity `__main__` exists; tested through original adaptive-panel + focused modules. Historical receipts reused from the same Jan 1 independent HMT12 evidence execution; all 260 candidate receipts are its own fresh runs. Do not edit historical record to accept this source or use results as production approval. A distinct reviewed source record must seal tested exact bytes and be independently verified before any CI admission.
