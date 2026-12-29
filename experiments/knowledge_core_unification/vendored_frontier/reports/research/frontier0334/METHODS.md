# Reading Frontier 03.3.4

[Primary protocol at launch](https://github.com/GitMaxer/lane1beta/blob/27cba7d0b494754974f4d7b3ba7d38969947cf94/reports/research/frontier0334/README.md)
· [Exposure protocol at launch](https://github.com/GitMaxer/lane1beta/blob/073dc8c4c3a9bdbbf97e35f4cefbe7c2507c463f/reports/research/frontier0334/EXPOSURE.md)
· [03.3.3 transfer result](../frontier0333/TRANSFER.md)

## Two questions about initiation

In the previous four transfer cohorts, 21 of 64 free answers using the
signed axis began and ended with EOS. In those 21 cases the intended
word uniquely ranked second. That observation motivated this test.
It does not count as a control for a newly trained owner. All primary
contrasts use the same trained state, prompt and vocabulary within a run.

1. Can a direction shared by both possible answers reduce these stops?
2. Can changing the query only at position zero preserve correct later
   stopping, including the ability to remain silent when appropriate?

Seed 1889 is paired with 1893 for clothing, 1890 with 1894 for appearance,
1891 with 1895 for actions, and 1892 with 1896 for possession. Every owner
learns the four words for its one family. The fresh seeds use identical
stimuli, so this is a replication across initializations. The two
[exposure](EXPOSURE.md) pairs use the earlier expanded questions and
train all nine words on each owner. Raw outcomes across these different
curricula cannot isolate a single change in vocabulary size.

## Query geometry

The [planner](../../../tools/probes/frontier_initiation.py) inherits the
[bidirectional address](../../../tools/probes/frontier_bidirectional.py).
A controlled frame provides two equal-length parallel clauses that differ
at two separated words. Question words are compared to slot traces. Exactly
one source role and one row must match. A lexical collision, missing cue,
unsupported frame or weak projected signal uses stock behavior. The older
question-only fallback is not used. All prompts are synthetic English
stimuli. The neural states, training updates, decisions and clocks come
from the actual Ziwago Flat runtime.

Let d be the normalized main effect of the opposite role in the local
2×2 table of complete clauses. It is the signed direction used by axis
in 03.3.3. Let x and y be the two opposite slot codes already available
to the address matcher. Define

    m = (x+y)/2
    c = unit(m − d(d·m))
    first = ||native|| (cos(θ) d + sin(θ) c)
    later = ||native|| d

Interchanging the two candidate rows leaves the unsigned term symmetric.
The shared component depends on the role and scene. It is fixed across
the two possible answers for the same role when d changes only in sign.
In particular, when d approximates unit(x−y), x and y have unit norm
and the angle is suitable, the combined direction can approximate one
of the original lexical vectors. This is a plausible shortcut in this
binary design. It does not prove a distinct learned speech-initiation
circuit or a representation of unmentioned facts.

The low, start and high conditions use 15°, 30° and 45°. Minus points
away from the center. Sham rotates by 30° toward a deterministic sine
vector projected orthogonal to d and c. Opposite reverses d while leaving
the common component oriented as before. Scene computes the unsigned
term from all four slot codes. Sustain uses the start direction at every
step. Half uses the normalized sum of the native and axis unit directions
at every step. These additional arms diagnose sensitivity and timing.
The locked primary contrast remains start vs axis even if another arm
scores higher. Equal angles refer to departure from d, not departure
from the original native query.

## Actual free rollouts

[Native instrument](../../../tools/probes/frontier_initiation_native.py)
wraps the instance's decoder aggregation to record the unmodified query,
prepared input and CA3 poles. A temporary wrapper passes the planned query
to the original full-vocabulary distribution call at each position. The
original greedy generator controls subsequent prefixes. The observer
independently checks event status, raw ranks, EOS evidence, distribution
windows, token commits, termination, clocks and the decoded surface. It
also verifies logits against the physical decoder read multiplied by
the unchanged projector on eventful steps. Candidate IDs must be exactly
0 through 50,256 in order. The expected IDs are used solely for observation
and scoring. A dummy diagnostic label for silence and fallback is discarded.
There is no target-driven retry, prefix replacement, EOS mask or extra score.

Each primary owner has 192 relation rollouts, 32 instruction rollouts,
12 unmatched prompts including comparisons, and 16 lexical observations
including the post-panel recheck. Twelve repeats verify reproducibility
within the restored owner. Each exposure owner has 128 relational and
54 lexical rollouts, plus two repeats. Repeats and lexical rechecks
never inflate the accuracy denominator. A repeated seed on another machine
does not guarantee an identical model state.

## Scoring and failure modes

- A correct one-word response requires its ID followed by EOS. A reciprocal
  pair requires two independently generated exact answers to inverse
  questions about the same assertion. A complete scene requires all four.
- Immediate EOS has an observed winner of 50256 at position zero. A missing
  physical event is a separate outcome with no committed ID at that step
  and no score. The absent count includes a failure on any step.
- A correct start requires the correct first content ID. A termination
  error is a correct start without the required next EOS. A rescue requires
  a baseline immediate stop and an exact new answer. Newly missing responses
  cannot count as rescues.
- The target-minus-EOS score compares the first target with EOS. The
  pair gap compares it with the other possible answer. Full margin compares
  it with the best competitor among the entire vocabulary. EOS margin is
  EOS minus the strongest non-EOS alternative. All use actual native scores
  without rescaling. A positive pair gap alone is insufficient. Report
  target-minus-EOS changes only when both first events exist.
- The two-word target is the linked partner followed by the original cue
  and then EOS. The silence requests need immediate EOS. They are novel,
  artificial instructions. Failure can reflect a lack of instruction
  learning as well as a limitation of the readout. A matched fallback
  requires exactly the stock response and receipts, irrespective of whether
  the organism spoke. The three fallback prompts are unscored.
- Same-owner contrasts by question, order, swap and direction are dependent.
  The unit for replication is a trained instance. Report every owner,
  the four fresh seeds and the lexically qualified subset. No binomial
  confidence claim treating prompts as independent samples is warranted.

## Reproduction and fields

Use Python 3.11 from the repository root for offline verification. Download
the geometry.log artifacts of the [main run](https://github.com/GitMaxer/lane1beta/actions/runs/52511822833)
and [exposure run](https://github.com/GitMaxer/lane1beta/actions/runs/52512212038).
Extract each under a directory named by seed, with -blocked or -interleaved
appended for the exposure study. The following commands use Bash expansion.

    python -m unittest discover -s tests -p 'test_frontier*.py'
    python -m tools.probes.frontier_initiation_audit {1889..1896}/geometry.log > main.json
    python -m tools.probes.frontier_initiation_audit --exposure {1897,1898}-{blocked,interleaved}/geometry.log > exposure.json
    python -m tools.probes.frontier_initiation_tables --main {1889..1896}/geometry.log --exposure {1897,1898}-{blocked,interleaved}/geometry.log --out reproduced
    python -m tools.probes.frontier_initiation_chart reproduced

The [offline auditor](../../../tools/probes/frontier_initiation_audit.py)
expects 271 and 195 FRONTIER0334 records per main and exposure job,
respectively. It checks consistency of the supplied records. It cannot
certify arbitrary third-party logs or reconstruct omitted vectors.
The training, restoration and output fields originate in start.source,
labels.mapping, train, trained.owner, response, repeat and end.
The [ledger writer](../../../tools/probes/frontier_initiation_tables.py)
keeps prompt, mate, expected IDs, output, actual IDs, timing, rank, route
and event evidence. JSON-decode fields ending in _json after CSV parsing.
Empty scores are missing. Null expected IDs represent unmatched prompts.
An empty string and a string containing only the EOS marker are different.
Query and read hashes cover numeric observations. The raw receipt hash
refers to the observed native calls. These values do not identify
an independently retrained owner.

The Linux workflows use isolated CPU runners, pin the production tree,
verify the public BPE assets and keep a 3.5 GiB and 3,900 s monitor per
process. Do not copy their Linux launch commands onto the Windows host.
Its local run policy and master checkpoint protections still apply.
