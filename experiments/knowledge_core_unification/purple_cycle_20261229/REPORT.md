# Multidimensional Purple — autonomous engineering cycle, 29 Dec 2026

**Result:** 14 completed experimental waves P04–P17 (P04 two subwaves),
36,456 actual native physical ticks, 3,176 native SLL updates, 2,296
native free evaluations, across fresh seeds and deliberately matched
exposed replays. 123 focused tests rerun serially and **9 additional
cycle-level verification tests** passed (132 test executions in this
final verification; earlier individual runs not double-counted).
All native experiments CPU, public GPT2 BPE vocabulary 50,257.
Prior physical replays counted as actual executed ticks, not
independent evidence. Smoke/tamper/synthetic tests not in tick totals.
No default activation, no shared/main writes, no GPU qualification.
Raw native owner/state/weight/trace receipts retained locally; only
reproduction code and scalar summary/report outputs published.

| wave | strongest result | native ticks / SLL / free |
|---|---|---:|
| [P04](../purple_context_v4/RESULTS.md) | compensated local credit; full native window A7/8 vs adaptive3/8, strict acquired owner retains A4/4 after attempted B | 3,356 / 403 / 352 |
| [P05](../purple_context_v5/RESULTS.md) | common actual source-only proposal: stock0/8, projected4/8, compensated5/8; no strict A gate | 2,280 / 191 / 144 |
| [P06](../purple_context_v6/RESULTS.md) | exact acquired replay; hard A4/4+B2/2 after B8, dose A0/4+B2/2; margin constraint not enough | 2,260 / 189 / 132 |
| [P07](../purple_context_v7/RESULTS.md) | binary context centering A8/8 vs raw/sham4/8; B4/4, retained A7/8 | 2,640 / 208 / 160 |
| [P08](../purple_context_v8/RESULTS.md) | independent hard-credit replication 1/2 seed gates; transient A0/4 then final A4/4+B2/2 vs dose A0/4+B2/2 | 2,612 / 312 / 104 |
| [P09](../purple_context_v9/RESULTS.md) | 3-context center 2/12 despite stronger geometry vs raw7/12; continuation failure | 3,588 / 281 / 216 |
| [P10](../purple_context_v10/RESULTS.md) | changed global frame before learning changes all 8/8 old reads and loses one answer; frozen frame equal16/16 | 5,028 / 381 / 312 |
| [P11](../purple_context_v11/RESULTS.md) | direct reverse training4/4, unseen inverse0/4; no automatic role inversion | 2,672 / 282 / 128 |
| [P12](../purple_context_v12/RESULTS.md) | 3-context half/full/ridge each6/12 vs raw4/12; none universal | 4,672 / 381 / 288 |
| [P13](../purple_context_v13/RESULTS.md) | old W alone0/4, prior tick roots + new W4/4; one native recovery window4/4 on B owner without restoring body or W | 840 / 70 / 48 |
| [P14](../purple_context_v14/RESULTS.md) | enrollment owner change localized to BPE cache and one sensory cache entry; all16/16 old readings equal | 560 / 32 / 40 |
| [P15](../purple_context_v15/RESULTS.md) | phase-only centering did not solve three-context closure; raw onset, center continuation6/12 vs raw7/12 | 2,396 / 188 / 144 |
| [P16](../purple_context_v16/RESULTS.md) | membrane and metabolic states restore disjoint two correct old answers; combined only2/4, not full reset solution | 900 / 70 / 60 |
| [P17](../purple_context_v17/RESULTS.md) | cap1 recovery helps center2/12→4/12; raw7/12 unchanged with zero extra windows | 2,652 / 188 / 168 |

## Decisions
1. The multidimensional source representation is important, but not
   the sole bottleneck. Binary contrast works, three-context evidence
   mixed and aggregate unfavorable (full center8/24 vs raw11/24 on
   four different prospectively fixed seeds). Preserve old frame,
   don't globally recenter live enrolled identities. Source cache
   changes alone are not loss of knowledge.
2. Hard compensated orthogonal native credit is the best continual
   candidate so far. It protects old teacher-read directions, but
   actual free functional availability can temporarily collapse. Do
   not conflate retention after B8 with uninterrupted retention.
3. Strongest actionable discovery is native physical availability:
   eventless tissue may contain accessible knowledge in current W.
   Bounded existing eventless recovery (cap1) repaired a matched
   A0/4→A4/4 case without training/restore, while three-context
   extension improves but does not solve speech/stop. A metabolic
   or membrane reset is not the answer; native state interventions
   are diagnostic only.
4. Learned roles and source geometry alone are not a knowledge
   graph, nor proof of inverse semantics. Qualify actual shared
   witnessed fact trace before combining candidate mechanisms.

[Prospective integration gate and scientific references](NEXT_GATE.md).
[Scalar manifest](CYCLE_MANIFEST.json), [qualification](qualification.json).
The stdlib-only verifier checks all 15 pinned scalar summary hashes,
per-arm counts, cross-wave findings, and exact 123-test serial log.
It is intentionally not a release authorizer. It cannot replace
regenerating raw native receipts via the wave-specific guides.

Verification:
```sh
python verify_cycle.py
python -m unittest -v test_cycle
# To rerun all focused suites after regenerating raw local receipts:
PURPLE_ASSETS=/path/to/public-tokenizer-assets bash run_focused_tests.sh
```
All exact wave commit pins are in CYCLE_MANIFEST.json. The common
reference is pinned at 7f2f63349d0a348148ecf42826e6daf2cab6f6e3 and
main at 3d230e2ccb419d8a165e19933b7151db8dc1cfb9 at verification; only
multidimensional-purple was written. Source-only scope is a research
candidate, not fact authority. No private checkpoint installed.
