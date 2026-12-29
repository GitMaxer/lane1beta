# V640 planned observable-cue episode link-layer diagnostic

**Pending tests and audit**, not a native speech feature or automatic latent boundary detector. Motivated by the independent pinned companion [operator stream report](https://github.com/GitMaxer/lane1beta/blob/2b3864f6c5345a30f0cfc9c314da5e4a847b67d9/reports/research/operator_stream/README.md): 96/96 original source links, full shuffle 4/96 among 50 accepted, and correct sign can hide wrong link. No companion code merged.

Controlled event fields (kind, noun, colour, recurring location cue) supplied explicitly from visible observation text; actual public BPE/VSA fingerprints computed for noun, colour, location. No latent scene ID or source pair fed to matcher, no end-to-end parsing. Four events, same noun repeated across two scenes; source truth and sign evaluate only after causal pass. Exhaust all 24 permutations, window/capacity 8 for both modes. Nearest unmatched noun within window vs unique same visible cue, no cue→no-write, >1 pending same cue→ambiguous. Cue swap sham preserves latent truth but intentionally changes observed cue; cannot expect truth recovery then. Cue-free identical observed histories have two opposite hidden pairings, neither distinguishable by learner; compare both latent scores without changing decisions. Repeated identical cue collision tests that observable cue need not be unique. Count true source links, sign-correct even if wrong link, and both-correct separately. Explicitly no native teacher write or free text output; future native integration only after evidence.

Methodological sources: Reynolds, Zacks & Braver (2007), [A Computational Model of Event Segmentation From Perceptual Prediction](https://pubmed.ncbi.nlm.nih.gov/21635310/) identifies prediction error as candidate automatic boundary signal; this diagnostic uses visible cues rather than learning such a signal. [Event Perception: A Mind–Brain Perspective](https://pmc.ncbi.nlm.nih.gov/articles/PMC2852534/) gives cognitive motivation for contextual grouping and boundary updates. These do not imply Lane1 native performance.

## Result on two actual sensory fingerprint seeds 6319 / 6321

Each seed exhaustive 24 permutations × 2 expected links per condition. Totals **per seed**:
| Condition | Policy | Accepted | Lineage correct | Sign correct | Both correct |
|---|---|---:|---:|---:|---:|
| Observable cue | Nearest window | 48 | 24 | 48 | 24 |
| Observable cue | Unique cue | 48 | 48 | 48 | 48 |
| Cue swap sham | Unique cue | 48 | 0 | 48 | 0 |
| Cue-free | Nearest window | 48 | 24 | 48 | 24 |
| Cue-free | Unique cue | 0 | 0 | 0 | 0 |
| Cue collision | Unique cue | 32 | 16 | 32 | 16 |

Actual fingerprints derived from BPE/VSA of explicitly given source-layer fields, not source parsing. Cue-observable correctness doubled; swapped cues fool the matcher completely despite perfect sign. Repeated same cue yields 16 wrong links among 32 accepted: local uniqueness at commit time is not proof of global episode identity. Cue-free identical observed histories, same outputs: forced window matches only half the archived pairs and can obtain correct sign regardless of latent truth; unique-cue policy stays no-write. No claim sign correctness means source truth, no claim of automatic segmentation; this is a controlled diagnosis of information availability and deceptive cues, not native teacher or generative result. Three targeted pure tests passed. Need causal observation-level boundary/cue reliability before any write, and evaluate wrong-source writes explicitly. Companion branch untouched.
