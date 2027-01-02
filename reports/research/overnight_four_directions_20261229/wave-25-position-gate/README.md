# Wave 25 — positional localization of plasticity in the actual native mesh-vector encoder

## Strongest new candidate: isolate EOS credit at this one writer

Twelve real native replays across three seeds (193 and 194 with a common suffix, independent seed192 with distinct suffixes), each starting from the same verified seed-specific lexical/role bank. Gate only the existing **mesh-vector encoder matrix writer** by actual native onset flag and trainer target EOS. All other native writers, including protected W credit at EOS, remain active. No output head, no query-label injection, no fake target. Four arms; no selective seed dropping. The final two raw archives completed 11:41:34 EET, before the 11:46:33 cutoff.

| Seed | Native encoder allowed at | After known off/factor | Old lexical | actual writer moves |
|---|---|---|---|---:|
|192|content (both non-EOS positions)|4/6,5/6|4/6|16|
|192|onset only|4/6,4/6|4/6|8|
|192|continuation only|2/6,3/6|4/6|8|
|192|EOS only|1/6,2/6|4/6|8|
|193|content|5/6,5/6|6/6|16|
|193|onset only|4/6,5/6|6/6|8|
|193|continuation only|5/6,5/6|6/6|8|
|193|EOS only|3/6,4/6|6/6|8|
|194|content|5/6,5/6|6/6|15|
|194|onset only|5/6,5/6|6/6|8|
|194|continuation only|5/6,5/6|6/6|7|
|194|EOS only|1/6,1/6|4/6|8|

Across three seeds, same six known response cases per seed and physically decoded byte+learned-EOS outcome:

| Arm | No cue | Factor cue | Factor held-out forms | Old lexical | Actual nonzero matrix writes |
|---|---:|---:|---:|---:|---:|
| content only |14/18|15/18|9/12|16/18|47|
| onset only |13/18|14/18|8/12|16/18|24|
| continuation only |12/18|13/18|8/12|16/18|23|
| EOS only |5/18|7/18|5/12|14/18|24|

**A causal seam beyond simply smaller norm:** both non-EOS content phases admit 47 actual matrix writes, almost twice the 24 in EOS-only, yet 15/18 vs7/18 correct factor responses. In seed194 the measured matrix displacement is 0.1834 content vs0.1915 EOS-only, comparable global magnitude, but 5/6 vs1/6 with old lexical6/6 vs4/6. This is not a rigorously norm-matched position comparison; however it falsifies a simple "fewer writes always improve" explanation in this controlled set. Wave24 fixed 10% cap failed independent seed192; here content-only reached 5/6 factor and 4/6 off compared with 2/6 in both 0.1 arms, although old lexical remained4/6. Thus this candidate is stronger than global freeze, full old-input projection or fixed cap for the measured small population. It is not proven on varied-length natural text, more seeds, arbitrary response vocabulary or larger training, and **should not become production default yet**.

All 284 scored local SLL events retain native protected W update; 118 actual selected mesh-vector matrix mutations and 166 actual zero-mutation gated events, with exact unchanged matrix SHA in every rejected position. Native onset matches position zero; one eventless position in seed194 is not counted as a scored update. EOS remains learned by W and all other native receivers. Source known288/288, negatives0/240 owner/head, but 200/240 still emit content. Source authority does not guarantee calibrated output silence.

Actual accounting: 22,880 physical ticks, 7,424 persistent training ticks including 1,664 new role and 1,728 role-bank writer ticks; 1,076 SLL updates incl 284 new scored protected W updates; 132 verified owner replay instances; 768 public and 96 teacher calls. 64 focused tests (32 pinned native, 32 local/actual archives) passed, native panel runs all finished before cutoff, receipt validation and publishing completed after cutoff. No additional learning experiments after window. CPU only.
 
Next: integrate a test-only stage in Frontier 02.4 with independent varied-length sequences, mixed suffix frequency, old and new identity/role, equal native update norm control and negative calibration. Specifically compare full writer, EOS-only, content-only, matched local norm, and zero writer; preserve native W EOS credit. Confirm actual margins at every continuation position, including full 50,257 vocab, and exact rollback. Wave26 independent post-hoc actual same-W data show restoration at suffix-versus-EOS positions.

Reproduction: from workspace root, source `overnight-wave25-position-gate/env.sh`; run `python overnight-wave25-position-gate/position_run.py --assets lane-web-r2-assets --dir overnight-wave25-position-gate --prior overnight-wave17-response-span --role-prior overnight-wave19-role-witness --lane-prior overnight-wave21-role-lane --seed 192 --mode content_only` (repeat seeds and modes). Original actual raw archives SHA-identified, transparent aggregate and compact receipt excerpts published. Native source pin `4aa429014f4a06ddc96b5140081389e98d477b6b`.
