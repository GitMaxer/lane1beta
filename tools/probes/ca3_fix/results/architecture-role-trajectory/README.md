# Stage03 — role filling and relational trajectory localization
Two fresh fixed independent native CPU seeds 1973/1979, real GPT2, 4x256, consistent ordered-residual query path. Four native training items per seed: two giver/recipient assignments with same nouns and same scene object, both opposing questions. Three matched waves, 36 actual teacher pairs/360 ticks. Heldout scenes: same object passive paraphrases, new object active, new object passive. All 16 actual outputs full vocab Mesh, true EOS. No role labels passed to generation, no symbolic answer injection or learned test answers.

| Actual target + EOS | 1973 | 1979 |
|---|---:|---:|
| Initial (all 16) | 0 | 0 |
| Trained active /4 | 2 | 2 |
| Heldout new object active /4 | 2 | 2 |
| Heldout same object passive /4 | 1 | 2 |
| Heldout new object passive /4 | 2 | 2 |
| Total /16 | 7 | 8 |

Every onset eventful; no paired opposing role or actor reversal yields both correct on either seed (0/8 each contrast per seed). Existing actual learned role binder map remains empty on both; none of 32 after-training queries engages a learned binding. Thus do not interpret this run as a failure of a trained role-binder, rather absence of automatic engagement in this short curriculum.

## Actual geometry after acquisition (mean cosine, 8 matched active anchors per seed)
| Signal | 1973 semantic paraphrase | 1973 actor reversal | 1979 paraphrase | 1979 reversal |
|---|---:|---:|---:|---:|
| raw input | .889 | 1.000 | .820 | .999 |
| chosen transmitted query | .635 | .963 | .588 | .963 |
| actual first decoder read | .936 | .987 | .895 | .974 |
| identical selected CA3 poles /8 | 2 | 6 | 4 | 8 |

Opposing question role flip chosen cosine .934/.920, read .963/.966, same CA3 poles 0/8 both. Native selected IDs thus distinguish question role but fail to consistently distinguish actors; native read collapses both. Raw reversal almost identical though semantic answer changes. The desired topology is the opposite: semantic paraphrases should be closer than assignment reversals, with role-specific response separation. This is measured across actual traces, not a claim that cosine alone determines behavior. Equal expert-name trajectories on 1979 both semantic paraphrases and reversals (8/8 each) thus too coarse to decide semantic identity.
Next: test role/identity order-sensitive address with coupled train and read, and train-only role inference on new objects; preserve token and role identities, use matched fixed active-bit budget and sham, avoid hard labels from test. First vocabulary collision audit separately published (architecture-sdr-address-collision); lexical collision and bag-address order are distinct mechanisms.
64 native free, 473 eval ticks, 720 train ticks/140 updates, four exact group restores, 64/64 source/cue qualified, all guards exit0. No production default.
