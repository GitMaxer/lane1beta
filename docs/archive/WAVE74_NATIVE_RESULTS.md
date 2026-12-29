# Wave74 native results — 2026-12-29

Research commit `3bdb2a27dedeff62d7b2addca93c31d4217f85b8`, [Actions run 52560089409](https://github.com/GitMaxer/lane1beta/actions/runs/52560089409). Both jobs succeeded: primary 162624728809 (110 contracts + one full native test, 481.36 s experiment), replication 162624728621 (110 + one, 630.49 s). Both ZIP digests verified against GitHub artifact metadata: primary 18164215576 `69afe7b9cebb6c9141e06fff90ca749ed24a2eb1f7cd607dfcc952a878191a8d`, replication 18162719437 `94268bee6828b3fdf7cddae40eb64ff543d2ee18596d74030f8d336a64e9f91e`. Results below from JSON artifacts and compact logs. Physical ticks 6800 each, executed evaluation 11400 / 12684. Both `MATCHED_CUE_FACTORIAL` and passive observer identities true. No release.

| Intact history | Primary | Replication |
|---|---:|---:|
| Certified support contacts | 80 | 58 |
| Actual local threshold dose (train / protected, summed mV) | 4.735073 / 5.631405 | 4.083012 / 3.527943 |
| Actual local modulated cells (all execution occurrences, train / protected) | 980 / 1091 | 749 / 793 |
| Local same-current-state gained spikes (train / protected) | 0 / 0 | 0 / 0 |
| Diffuse same-current-state gained spikes (train / protected) | 0 / 1 | 0 / 0 |
| Local vs passive changed margin observations, selected aligned | 2941 | 2299 |
| Local vs passive changed emitted spike observations, selected aligned | 0 | 0 |
| Local vs passive raw score changes | 0 | 0 |
| Diffuse vs passive raw score changes | 4 | 0 |
| Exact train responses, all modes and histories | 2/4 (1 unavailable) | 2/4 |
| Exact protected responses, all modes and histories | 0/6 | 0/6 |
| Previously correct train retained | 2/2 | 2/2 |

Full paired reversal under each mode: selected margin changed 2383/2826 (passive), 2441/2849 (local), 2343/3040 (diffuse); zero selected spike or free response changes. Same-state diffuse gain also appears on primary reversed (one protected occurrence), not evidence of learned-memory specificity. Primary local/diffuse nominal matched rows 134/136 (both histories), replication 168/168. Realized summed L1 gap on common selected rows 0.016209/0.014336 mV intact; matched representation within stated rounding bounds on 134/136 and 168/168 rows. This is not exact identity of realized doses.

## Opportunity localization

On passive selected-prefix frames, consider only direct-positive/energy-eligible, comparator refractory-open, final metabolic latch-open and subthreshold cell occurrences. Support additionally requires positive live cue share. Strict comparison (gap < allowance); unrounded potential, not simulated spiking. Counts are occurrences, not unique cells. Same support minima for reversed as intact.

| Intact | Primary train | Primary protected | Replication train | Replication protected |
|---|---:|---:|---:|---:|
| Open subthreshold | 5356 | 5638 | 4865 | 5097 |
| Supported | 195 | 237 | 200 | 246 |
| Minimum supported gap (mV) | 0.319710 | 0.374268 | 0.110054 | 0.346352 |
| Supported gap < 0.25 mV | 0 | 0 | 6 | 0 |
| Reachable under actual local nominal proposal | 0 | 0 | 0 | 0 |
| Reachable if allowed whole frame budget (bounded at 0.25 mV) | 0 | 0 | 0 | 0 |
| Maximum nominal local dose on those supported observations (mV) | 0.054063 | 0.077579 | 0.029568 | 0.018979 |

The earlier Wave73 near-comparator population overlaps weakly with Wave74 actual cue-supported cells. An unchanged 0.25 mV cap and merely redistributing the existing frame allowance cannot reach any of these observations. Support terms are nearly equal across intact and reversed histories; they are live transmitted terms, not isolated fresh-origin mass. No evidence of improved recall. Wave75 tests bounded stronger cue amplitude with a same-budget native dendritic redistribution control, not a deployed policy.

## Exact native free responses (verbatim)

Source: artifact JSON path `arms.fixed.cue_excitability.experiment.capacity_branches.paced_post_coverage.aging_factorial.arms.selective_ff_{intact,pair_reversed}.cue_reads.{observe,cue_local,cue_diffuse}`; case fields `split`, `response`, `status`, `wave69_threshold.positions[].rows[].cue`. All three response/status pairs identical for each case and history in each seed (verified below).

### primary

```json
{
  "protected/a": [
    "protected",
    "",
    "incorrect"
  ],
  "protected/b": [
    "protected",
    "",
    "incorrect"
  ],
  "protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065": [
    "protected",
    "Agent 3.",
    "incorrect"
  ],
  "protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326": [
    "protected",
    "Person 4.",
    "incorrect"
  ],
  "protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac": [
    "protected",
    "",
    "incorrect"
  ],
  "protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d": [
    "protected",
    "Agent..",
    "incorrect"
  ],
  "train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a": [
    "train",
    "Agent..",
    "incorrect"
  ],
  "train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13": [
    "train",
    "Person",
    "unavailable"
  ],
  "train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e": [
    "train",
    "Agent 3.",
    "correct"
  ],
  "train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb": [
    "train",
    "Person 4.",
    "correct"
  ]
}
```

### replication

```json
{
  "protected/a": [
    "protected",
    ".",
    "incorrect"
  ],
  "protected/b": [
    "protected",
    "Agent.",
    "incorrect"
  ],
  "protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065": [
    "protected",
    "Agent.",
    "incorrect"
  ],
  "protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326": [
    "protected",
    "Agent..",
    "incorrect"
  ],
  "protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac": [
    "protected",
    "Person..",
    "incorrect"
  ],
  "protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d": [
    "protected",
    "Agent..",
    "incorrect"
  ],
  "train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a": [
    "train",
    "Agent.",
    "incorrect"
  ],
  "train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13": [
    "train",
    "Person 2.",
    "correct"
  ],
  "train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e": [
    "train",
    "Agent..",
    "incorrect"
  ],
  "train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb": [
    "train",
    "Person 4.",
    "correct"
  ]
}
```

