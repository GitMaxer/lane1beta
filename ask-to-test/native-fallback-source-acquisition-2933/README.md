# Ask to Test — independent CA3 fallback-source acquisition, seed 2933

Responds to [request 8192069505](https://github.com/GitMaxer/lane1beta/issues/22#issuecomment-8192069505).
Independent of the reported seed 2917 result. Current native runtime
87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71,
checkout d8bce5d6c5147b59b21cd331584a1efc85435c44, 4×256 native CPU
Torch 2.14.1+cpu, GPT-2 BPE 50,257. No private owner, no production
policy, no heldout fitting, no target-aware source or decoder authority.

Fixed new identities ant/bee and wolf/bear, two train and one heldout
template per identity, 72 actual balanced lessons per arm. All four fresh
owners equal at pristine panel/first train wave, identical fixed schedule.
12/12 initially eventful and 0/12 complete correct in every arm.
All local free probes fully restore owner/W/bank/clock. Pre-inventory
owner digest differs from the later shared pristine owner, explicitly
captured; equality of all four actual training starts verified.

## Results

| Arm | Train exact+EOS /8 | Heldout newly exact+EOS /4 | All /12 | First eventful /12 |
|---|---:|---:|---:|---:|
| Stock | 6 | 3 | 9 | 12 |
| Primary3 | 6 | 3 | 9 | 12 |
| Full source | 3 | 1 | 4 | 5 |
| Source-only sham | 0 | 0 | 0 | 0 |

All 4 native runs COMPLETE, 108 free observations / 776 eval ticks,
2,880 actual training ticks / 547 updates, 288 actual CA3 writes.
Guard RSS MiB: stock653.0 / primary3 707.5 / full783.3 / sham712.8, all exit0.
Sham is matched to primary3 source-slot cardinality/order and uses only
already observed nonprimary tokens; not matched physical state/geometry.
It lost all event availability at this fixed seed, so does not provide an
eventful post-training semantic comparison. Full also lost 7/12 events.
Do not collapse unavailability into learned semantic mistakes.

### Two distinct causal boundaries

1. **Pristine source loss independently reproduced:** stock and sham
   ant/bee share exact fallback IDs, analog query, actual first feature
   and full logits in 3/3 pairs. Primary3 and full separate source IDs,
   actual input/query, first feature and full logits in all 3/3 pairs.
   Four unchanged-source long controls each in primary3 and sham have
   exact stock raw-first feature/scores/decision parity. Correct reading
   was not acquired yet; random winners are not evidence of semantics.
   Primary3 restored short-pair query cosines 0.997538–0.998054 and full
   0.997811–0.997976 remain above the actual CA3 0.985 merge threshold.
2. **Actual write collision:** all four arms create exactly 6 poles and
   merge 66 of 72 writes. In wave 1, lesson indices 3 and 7 (zero-based)
   different identities merge into rows 0 and 5. Primary3 actual
   prewrite cosines .99753773/.99805385; full .99797642/.99788511; stock
   and sham at approximately 1. Both ant and bee write each mixed row
   9 times; trace status ambiguous, trace empty. Four long rows each
   retain the corresponding identity exclusively. Actual prepared query
   to normalized write query join audited at <1e-5, not a detached guess.
3. **Post-training lookup boundary:** all 3 short pairs in all 4 arms
   present distinct primary source IDs, actual raw query and SDR to the
   cleanup function, but select identical same-row poles (0 or 5),
   collapsing actual prepared/decoder query and full first-feature/score
   hashes. Eventful stock/primary3 both select bee, yielding 9/12 (ant
   0/3; bee/wolf/bear 3/3 each). Full has only one eventful short pair,
   which also selects bee; sham all eventless. Thus the original source
   filter is not the only cause: already distinct source evidence is
   collapsed at native learned pole admission/retrieval.
4. **Exact owner crossover (full-trained owner):** evaluating stock vs
   full fallback rule gives 12/12 same selected row, actual physical
   feature, full score digest and native decisions. Neither arm reached
   fallback in post-training crossover, so it is a *no-exposure control*,
   not evidence that changing a reached fallback can never help.

This confirms the central two-boundary result independently on a new
cohort and extends it with explicit native availability failure under
full/sham at this seed. Merely retaining source IDs before Mesh is
insufficient. Prospective next discriminator: preserve distinct real
source identity at actual writer admission and propagate chosen row
identity through cleanup/apical lookup; evaluate both matched source/
geometry shams and actual free + learned EOS, plus availability gate.
No further intervention or default promotion in this request.

## Reproduction

From exact checkout, set PYTHONPATH to checkout root and run each mode
with public GPT-2 BPE assets (single-thread CPU):
```sh
python /path/to/Ask-to-Test/ask-to-test/native-fallback-source-acquisition-2933/probe.py --assets /path/to/assets --mode stock > stock.jsonl
# Repeat --mode primary3, full, sham; collect guard stderr as <mode>.guard
python /path/to/Ask-to-Test/ask-to-test/native-fallback-source-acquisition-2933/audit.py /path/to/results
```
Report is source-only; AST clone proof in probe.py preserves every part
of the native method except the fallback assignment. Full compressed
raw native receipts and guards are under results/, summary.json contains
per-case and paired audits. SHA256SUMS covers all relevant files.
