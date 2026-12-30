# BLUE HMCE native source transport — pilot contract

## Exact inputs

- HMCE donor requested `ba94d96c1f06011e464bf6939a76c1fd04eea77b`; current engineering candidate `../blue_hmce_engineering/typed_geometry.py`. UKC reference `e6b2d20d6ff68846b574e15449f482e994f4e1d4`. Base Blue `c927dd19e93b33c49d6e1b1da59730db13d7a1ee`.
- Actual native runtime source digest `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`; unchanged stock runtime; pinned existing UKC training/physical/full-vocab observer helpers.
- True public GPT-2 BPE vocabulary/merges hashes `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783`, `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`; 50257 native vocabulary.
- CPU Torch2.14.1+cpu, numpy2.3.5 (may differ from earlier Blue runs). No GPU claim. Native 4×256, coincidence speech, 1 CPU thread, seed3371 and reserved 3389, no seed selection.
- Four participants Clara/Oscar/Diana/Felix. Literal observed mass integer (bounded [0,20]), kind and texture labels. Two paired train combinations, both directions, both question roles, two paraphrase wrappers = 16 train sources per phase. Two novel pair combinations + third wrapper = 8 held sources per phase. Phase A teacher identity answer, phase B separately supervised badge color (absent from prompt). Unsupported, ambiguous and conflicting negative rows no teacher answer.
- The grammar front end is supplied engineering, not learned semantics. Both participant records and literal role/context/path spans are extracted from raw UTF8 bytes, then joined to actual native BPE coverage. No selected correct answer role, target ID, score, or decoder weight enters geometry. First-phase only fit/cal source groups 12/4, two participant records each, held and second-phase disjoint. Frozen candidate across native use (no adaptation claim yet).

## Intervention

The candidate atlas emits a 64D typed vector per participant; bind the **two** grammatical participants by fixed signed permutation of the recipient, then sum and normalize. This is a fixed source-syntax role binder, not a learned role assignment. The question stays a literal context/path marker. At the actual stock native CA3 cleanup boundary, use a geodesic 0.35 radian offset toward the joint typed source direction in tangent space; preserve **actual original query norm**. Stock pass-through; matched-angle/norm sham uses fixed seeded tangent rotation orthogonal to the candidate tangent. Same seed/layout/bridge fit for candidate and sham; fixed and adaptive/dense variants share this transport. Stock CA3 cleanup/imprint/admission, Cortex/Mesh, teacher credit and SLL remain untouched. Unparsed sources pass through exactly, with no geometry authority; any stock native retrieval behavior is observed rather than suppressed. No inference-time answer mask, row force or target steering.

## Native preflight

Before any training, two stock bare-vs-wrapped exact repeats must match actual full score SHA, rank, physical receipts, output, owner and W. Mechanical pilot seed3371: stock/adaptive/sham on the same pristine owner, one native 4-lesson actual A wave each, 40 expected physical ticks and 8 teacher positions, 4 train +4 held known free rows pre/post, 3 negatives after training. Every arm restored to identical pristine owner/W/clock/RNG. This is **mechanical qualification**, not strict acquisition or evidence of continual learning. Preserve any genuine eventless positions, immediate EOS and actual incorrect content. The raw `learned_eos` flag alone can mean premature EOS; exact full content+EOS and separately actual first token are the relevant outputs.

## Qualified longer run

Three waves of 32 balanced source-train lessons (96) per phase, 24 actual known source free panel per phase. First-phase strict A24/B24 gate is necessary for a complete acquisition claim. If a deliberately marked diagnostic continuation runs despite partial acquisition, report retained among prior exact responses, never claim full acquired knowledge preservation. Both A→B and B→A independent from same owner baseline. Same-source dose/ticks and actual accumulated W/Mesh/temporal update norms reported; adaptive geometry does not itself ensure matched learning dose. Full vocab free generation max2 content+EOS; no forced score inference. Pair-collision measurements source-level opposing labels across raw query, actual CA3 input, selected pole, presented native input, read, and score. Spike count is proxy only, not hardware energy.

## Reproduce

From workspace root (actual exact source checkout and shared helper checkout):
```bash
RBASE=$PWD/lane1-multidimensional-blue
R=$RBASE/experiments/knowledge_core_unification/blue_hmce_native
H=$PWD/lane1-shared-md4/experiments/knowledge_core_unification
E=$RBASE/experiments/knowledge_core_unification/blue_hmce_engineering
P=$PWD/.venv-lane1-cpu/bin/python
export PYTHONPATH="$RBASE:$H/next_native:$E:$R" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$P" "$R/test_adapter.py"
"$P" "$R/run_native.py" --repo "$RBASE" --assets /tmp/lane1-ask-assets --modes stock adaptive sham --orders AB --mechanical --seconds 1500 --out "$R/results/mechanical_3371-new.jsonl"
"$P" "$R/audit_native.py" "$R/results/mechanical_3371-new.jsonl" --out "$R/results/mechanical_3371-new-summary.json"
```

No default activation or main/shared changes. Any geometry result is a research-only candidate.
