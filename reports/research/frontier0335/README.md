# Frontier 03.3.5 · Adaptive lexical geometry and speech binding

[Findings](RESULTS.md) · [Measured questions and outputs](MEASUREMENTS.md)
· [Terminal teaching](TERMINAL_RESULTS.md) · [Methods and reproduction](METHODS.md)

The assisted speaker answered 144 of 144 three-role questions with the
queried word left out of calibration. All nine words were familiar.
Across the two separate context experiments it completed none of the
two-word requests. This remains an isolated research prototype.

## Protocol fixed before collection

Research only, stacked on [03.3.4](../frontier0334/RESULTS.md) at
7a2d85d20d7cba317112588b63203494bf75e9de. In all four previous instances,
red and bag selected the same CA3 index on both isolated lexical questions.
The clause path accepts three-character content. The dense sensory path
downweights it, and the fallback can drop it. Shared selection alone
cannot identify the responsible mechanism.

Use seeds 1903–1906, one fresh Flat 4×256 CPU process per seed and condition.
Pin runtime and observer. Identical schedule of six waves, 18 presentations
per word, two lexical templates. All nine identities are familiar. No
relation or instruction is taught in this experiment. Keep every seed.
Match initialization procedure across workers. Compare interventions on
the same restored instance within a worker.

## Input intervention

Native keeps the ordinary curriculum. Contrast estimates document frequency
on distinct training **inputs**. Keep token codes present in at least two
and at most one quarter of those documents. Exactly one distinct such
token must be present in an utterance. During clause preparation only,
rotate each weak dense sensory read toward that token until cosine .85,
preserving norm and the orthogonal direction. If an attempt discarded
the token, its original input direction remains available. Leave SDR,
timing, the speaker, the CA3 retrieval function and all labels untouched.
Multiple cues disable the intervention. Record activations and changed
reads. No individual spelling has a dedicated rule.

Check lexical speech before evaluation with the intervention removed
(raw) and under the training condition (before). Each check contains
nine seen and nine withheld prompts. Repeat the nine withheld prompts
after the panel. Contrast is supported only if all four contrast instances
separate red and bag on both templates into distinct, consistent nonnegative
single poles, at least three gain exact responses for those two words,
no pair loses exact responses on the other seven in aggregate, and pooled
withheld accuracy improves. Report any individual regression and raw
results with the hook removed. This comparison tests a joint training
and input intervention.

## Multidimensional transfer

Use the same 36 three-role requests as 03.3.4. Two assignments, three rows,
six ordered role pairs, four questions per target. Reuse the direct role
contraction and original full-vocabulary observer. No ranks, winners, output
embeddings, expected answers or task flags enter query construction.
All altered first queries retain the original norm. Use direct after the
first decision, except that stock remains native throughout. Maximum three
decisions with one extra recovery window. Exact requires a learned EOS.

| Arm | First query |
|---|---|
| stock | Ordinary native query |
| direct | Retrieved role code |
| full | Centered ridge using all nine seen lexical pre-speech activations |
| shuffle | Full ridge with a cyclic one-place roll of activations |
| omit | Centered ridge with the nearest input code and its activation excluded |
| transport | Same eight inputs, with an isotropic gain in the unseen complement |
| bank | Nearest unlabeled CA3 pole if cosine ≥ .45 and lead > .08, otherwise direct |

Let X and Y be the centered unit input codes and observed pre-speech
directions of the retained anchors. Let d be the retrieved unit code
minus the retained input mean. Predict the following direction.

    g = clip(sum(X * Y) / sum(X * X), 0, 1)
    unit(mean_y + g d + d Xᵀ (X Xᵀ + .05 I)⁻¹ (Y − g X))

Omit sets g to zero. A centered eight-point fit spans at most seven
input dimensions. The gain preserves information outside this span.
Exclude the closest input by cosine at read time. If its cosine is
below .80 or its lead is at most .05, record a failed exclusion and use
direct. Audit the fold afterwards against the actual target on every
question. This is generalization to an omitted calibration pair. The
word still occurs in native training, the vocabulary and the input scene.
Bank is a separate exploratory arm and has access to all learned poles.

Primary transfer comparison on the four native owners is transport vs
direct and omit. Require correct exclusion on every request, pooled gains
in both exact and reciprocal accuracy over both baselines, more exact
than shuffle on every owner, strictly more exact than direct on at least
three owners with no decline on the fourth, and no broken ambiguity
fallback. Repeat the same decision separately on contrast. Report losses,
immediate stops, missing events, red and bag, calibration cosines and all
unqualified instances. No selection by lexical success.

For stock, transport and bank, add three ambiguous prompts, three
two-cue conjunctions, three silence and three two-word requests per
instance. Require stock parity under abstention. Instruction sensitivity
requires every matched ordinary, silent and two-word triple exact on every
instance. All answers are free native rollouts. Record 333 responses plus
seven verification repeats per instance. Audit upstream identity, clocks,
projector, lexical retention and restoration. No installation or checkpoint
write is authorized by these experiments.
