# CA3 Fix #44: redundant STOP training W credit gate, fixed B duration
[Predeclared nested B120/240/360 study](../../eos-credit-preregistration.md), [training-only STOP gate](../../credit_gate.py), same current runtime a352312e/seed1877 balanced consistent native A gate, projected W + existing B-only E/T/Mesh/router write inhibition. No inference EOS suppression, no upstream credit changes, no default/main policy. Native W write is skipped only on an actual bound eventful B teacher EOS position whose native prior already selects EOS. Otherwise same source native update.

## Verified intermediate B120 checkpoint (fixed longer doses still running)
Both arms reproduce the entire historical 32/32 initial and after-A raw native panel, actual native A8/8 with acquired lexical heldout, same native train gate. Native-stop reference reproduces **all48/48 historical projected+freeze initial/A/B120 raw rows**. Both B120 group owner restore receipts verified. Gate arm actual 10 redundant STOP W writes skipped (all 10 genuine EOS lessons had EOS argmax); upstream still20 genuine updated positions (10 content + 10 EOS). Native content write direction/credit unchanged by gate (live trajectories diverge modestly). 
| Actual B120 endpoint|normal STOP writes|skip redundant STOP only|
|---|---:|---:|
| old A exact content + learned EOS|6/8|**8/8**|
| old lexical heldout retained|2/4|**4/4**|
| new B exact|0/8|0/8|
| new B immediately EOS|8/8|**0/8** (old A content + learned EOS instead)|
| content same-read mean margin increment|+.21493|+.20732|
| EOS W actual delta norm sum|1.40297|0|

This is a genuine bounded old skill retention improvement and change to premature termination, **not an acquired B skill**. Content remains far behind; fixed B240/B360 endpoints must finish, no retrospective dose selection. [Intermediate actual receipts and summary](B120-checkpoint/). No complete-run claim yet; raw B120 group restoration validated, terminal guards still pending.

## Final B120/240/360 fixed nested result — both arms complete
Both guards exit0 (775/776 MiB). Each actual native A360 + three B120 waves, 720 physical training ticks, A initial→8/8 incl four newly acquired lexical heldout, all32 initial/preB native raw rows and train W/bank/credit/physical exact against prior projected-freeze. Normal STOP B120 repeats16/16 prior physical free rows (entire48/48 historical); every actual initial/A/B120/B240/B360 group owner restore verified. Total **160 actual free evaluations, 1,258 physical eval ticks, 1,440 native training ticks / 262 genuine scored updates**, no GPU. 
| fixed B dose | normal STOP A retained | gate A retained | normal/gate B exact | first available /16 both | immediate EOS normal/gate |
|---|---:|---:|---:|---:|---:|
|120|6/8 (heldout2/4)|**8/8 (heldout4/4)**|0/0|16|10/0|
|240|3/8 (heldout0/4)|**8/8 (heldout4/4)**|0/0|16|13/0|
|360|1/8 (heldout0/4)|**6/8 (heldout3/4)**|0/0|10|9/0|

At B360 gate exactly retains every eventful old A case (6/6); the two missing A cases genuinely eventless, no committed wrong token or rank. Normal control has same overall availability10/16, but chooses immediate EOS in nine of ten eventful cases. New B content **never** acquired in either arm at any dose; gate's eventful B cases select old A content then actual learned EOS, so termination behavior improved without semantic B acquisition. Do not equate eventless cases with forgotten content; no quiet/release tuning in this fixed run.

Actual B native update receipts, per wave:
| Dose wave | genuine scored positions per arm | redundant STOP W skips gated | B content mean native target margin ordinary / gated | content rank1 ordinary/gated |
|---|---:|---:|---:|---:|
|1|20/24|10|−9.229 / −8.859|0/0|
|2|23/24|11|−7.261 / −6.071|0/0|
|3|19/24|7|−5.967 / −5.054|0/0|

All28 gated skipped STOP positions genuinely eventful, bound actual pre-learn EOS already correct; native upstream still marks genuine scored/updated. Actual W updates gated10/12/12 for content, zero STOP W delta (ordinary writes20/23/19). Every eventful B content position remains rank>1 immediately after detached same-read update, though actual target margins steadily improve. Protected prior A train span L2 drift remains tiny (~1.31e-5 ordinary,9.83e-6 gated final); E/T/Mesh/router actual hashes frozen across each B wave, local native physiology and other updates active. More training alone does not close the new content margin in this tested dose, and physiological availability deteriorates at B360. This is stronger evidence STOP write over-reinforcement drives part of retention/termination loss; the old memory result is real and robust across these nested doses on the *same owner*, not independent-seed generalization.

[Full nested summary and actual receipts](nested-summary.json), [normal native](seed1877-eos-native-stop-native.jsonl.gz), [normal credit](seed1877-eos-native-stop-credit.jsonl.gz), [normal projector](seed1877-eos-native-stop-projector.jsonl.gz), [normal trace](seed1877-eos-native-stop-trace.jsonl.gz), [normal guard](seed1877-eos-native-stop.guard), [gated native](seed1877-eos-no-redundant-stop-native.jsonl.gz), [gated credit](seed1877-eos-no-redundant-stop-credit.jsonl.gz), [gated projector](seed1877-eos-no-redundant-stop-projector.jsonl.gz), [gated trace](seed1877-eos-no-redundant-stop-trace.jsonl.gz), [gated guard](seed1877-eos-no-redundant-stop.guard).

Next falsifiable stage: replicate the old-memory protection on a fresh genuinely acquired A owner, and investigate a separate **novel content credit / residual norm allocation** law with actual native CE and matched physical dose, because content rank does not reach1 even after three rounds while older competitors remain strong. Distinguish physiological availability at high pressure from genuine forgetting. No deployment/default change until joint old retention and B acquisition gates, not just 8/8 old memory at B120/240.
