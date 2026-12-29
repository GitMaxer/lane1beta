# Frontier 03.3.4 · Relational readout and speech initiation

[**Results from all 16 instances**](RESULTS.md) · [Three-role measurements](ROLE_MEASUREMENTS.md)

The exploratory three-role readout addressed 144/144 structured requests.
With lexical calibration, 103/144 ended in the requested word and EOS.
The native baseline reached 10/144. No instance in that experiment passed
all lexical controls. Keep the readout experimental.

**Hold the first-step rotation.** On qualified instances the original and
rotated queries each yielded 84/112 correct answers. All changed decision
sequences had the same intended word, Mark. Interleaving improved lexical
retention in two paired nine-word experiments.

[Main findings](PRIMARY.md) · [Measured panels](MEASUREMENTS.md)
· [Methods](METHODS.md) · [Exposure study](EXPOSURE.md)
· [Three-role extension](ROLE_SPACE.md)
· [Original protocol](https://github.com/GitMaxer/lane1beta/blob/27cba7d0b494754974f4d7b3ba7d38969947cf94/reports/research/frontier0334/README.md)

![Ordinary and first-step readout on the same questions](outcomes.svg)

## Fixed design before measurement

Research only, based on 03.3.3 at 158886f4ce90bb9452a3aa88bacd3aa2bf445c2f.
Recreate the four small transfer cohorts, seeds 1889–1892. Independently
repeat each family with a fresh seed 1893–1896 respectively. Keep the
same wording, role swaps, clause permutations and 72 lexical presentations
per owner. This separates initialization from family for one replication.
No relational, silence or two-word item enters training. Keep every seed.
Three native decisions maximum in all conditions. One recovery window
allowed. All 50,257 tokens compete, including EOS at every position.

Hypothesis: centering a relation can discard a component shared by the two
possible words. Let d be the normalized opposite-role main effect from the
whole-clause contrasts in 03.3.3. Use the same slot traces already computed
to address the two rows. Let c be the unit direction of the unsigned average
of **both** opposite slot codes after removing its projection on d. The
first-step query direction is cos(angle) d + sin(angle) c. Preserve the
native norm. No score, expected token, teacher prefix, response length
label or expected silence flag enters the intervention. Use d after step
zero unless specified. Unresolved or ambiguous addresses leave stock intact.

| Arm | First distribution | Subsequent distributions |
|---|---|---|
| stock | native | native |
| dual | 03.3.3 bounded query | same |
| half | normalized midpoint between unit native and d | same |
| axis | d | d |
| low | 15° | d |
| start, primary | 30° | d |
| high | 45° | d |
| minus | −30° | d |
| sham | 30° toward fixed unrelated tangent orthogonal to d and c | d |
| opposite | 30° with sign reversed on d only | d |
| scene | 30° with center over all four spans | d |
| sustain | 30° | same 30° |

**Primary comparison:** start vs axis, fixed before running. Report exact
one word plus learned EOS, paired gains and losses, correction of immediate
stops, new immediate stops, eligible margins, alternative preferences,
first-event support, correct starts without correct termination, reciprocal
pairs and complete scenes. Never promote a diagnostic arm by observed score.
Controls compare angle, sign, center specificity and duration. All 16
questions per arm share an owner. Four explicit silence requests and four
requests for the partner then the cue retain a unique address. Evaluate
stock, axis, start and sustain on these and three unmatched inputs.
A silent success requires an observed immediate EOS. Missing activity
never counts. A two-word success needs both tokens in order followed by
EOS. The matched first steps of start and sustain must be identical.
The two instruction tests are deliberately outside the training curriculum.
They test a limitation of a content-only rule and are not grammar lessons.

A qualified owner must emit all eight lexical probes exactly. A study
passes the single-word check only if at least two fresh-seed families
qualify, start improves over axis in pooled reciprocal pairs and corrects
at least one immediate stop in each seed group, and each qualified owner
has full first events, no lost axis hits, at least as many reciprocal pairs
as axis, and more exact answers than minus, sham and opposite. Report
eligible and complete samples separately. Advancing additionally requires
all four silence and all four two-word controls on every qualified owner,
fallback parity on every owner and native integrity checks. No installation
is authorized by this study.

Each native Flat 4×256 coincidence instance runs on a separate Linux CPU
worker with one Torch thread and monitored 3.5 GiB and 3,900 s limits.
Verify clean source, pinned Ziwago runtime, full ordered vocabulary, native
winner and surface receipts, clocks, fixed projector, exact repeat of the
first relation in every arm, state rollback and inactive lexical parity.
The public artifacts contain decision summaries, exact outputs, matching
keys and hashes. No checkpoints, raw states or private inputs are exported.
