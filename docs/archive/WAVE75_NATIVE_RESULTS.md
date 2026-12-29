# Wave75 native results — 2026-12-29

Commit `079811a829c3e8e67287e3fa38375a69445ca4c5`; [Actions run 52567766069](https://github.com/GitMaxer/lane1beta/actions/runs/52567766069). Both jobs succeeded: primary 162651495888 (116 contracts + full native experiment, 654.92 s); replication 162651495410 (116 + full native experiment, 567.33 s). Both ZIP SHA-256 verified: primary 18163838614 `1dfc2f360c1ff8db4d2e25ff16414192f6fd6239a561e27db0a6fa0b2a2458c1`; replication 18166350145 `d55099dbed6e16133f5c8d41d68a82687f9c1ddf01305f3ca89a4e883a0e2375`. Physical 6800 ticks each, executed evaluation 12116 / 13962. Both MATCHED_CUE_FACTORIAL with exact passive observer identity and no release. Cross-wave baseline drift despite nominal fixture seed labels; use only within-experiment matched endpoint contrasts.

Source JSON: `arms.fixed.cue_excitability.experiment.capacity_branches.paced_post_coverage.aging_factorial.cue_probe`, `histories.intact.summaries` (all execution occurrences), `within_history.intact` (common selected frames), `paired`, and `arms.selective_ff_{intact,pair_reversed}.cue_reads` for actual free answers.

| Intact history | Primary | Replication |
|---|---:|---:|
| Certified contacts | 81 | 60 |
| Instant local gained spikes train / protected (same current state) | 8 / 11 | 2 / 4 |
| Dendritic local gained spikes train / protected | 8 / 11 | 2 / 4 |
| Dendritic diffuse gained spikes train / protected | 19 / 24 | 3 / 7 |
| Instant vs passive selected spike changes | 13 | 19 |
| Dendritic vs passive selected spike changes | 13 | 19 |
| Dendritic vs instant selected margin changes | 734 | 811 |
| Dendritic vs instant selected spike / score / answer changes | 0 / 0 / 0 | 0 / 0 / 0 |
| Dendritic vs passive raw score changes | 21 | 10 |
| Dendritic vs passive free response changes | 1 | 1 |
| Dendritic vs diffuse selected spike changes | 28 | 117 |
| Dendritic vs instant nominal matched selected rows | 112/112 | 200/200 |
| Dendritic vs diffuse nominal matched common rows | 17/104 | 140/188 |
| Dendritic vs instant actual common-frame L1 gap (mV) | 0.000172 | 0.000267 |
| Train exact passive and dendritic | 2/4 | 0/4 (3 unavailable) |
| Protected exact passive and dendritic | 0/6 | 0/6 (passive 3 unavailable, dendritic 2 unavailable) |

Intact vs paired reversed for every mode: zero selected spike or free response differences. Dendritic selected margin changes across paired histories 2178 / 4626. Paired reversal has the same 8/11 and 2/4 local gained spike occurrences as intact. Passive reachability train: 193/226 supported subthreshold observations, min gap 0.088486/0.041550 mV; old Wave74 nominal reachable zero/zero; instant and dendritic candidate 5/3 both. Dendritic redistribution nominal L1 on selected passive train 0.005665/0.005369 mV, protected 0.005401/0.002688 mV, very small. No exact gain: current local signal is not discriminative relative to retained replay source. Wave76 asks whether a frozen provenance certificate combined with live slow state and local presentation competition can distinguish retained episodes; not a deployed policy.

## Verbatim native free responses

Each row lists the actual response and status for each mode (expected references are not used in actuation).

### primary

```json
{
  "protected/a": {
    "observe": [
      "",
      "incorrect"
    ],
    "cue_local": [
      "",
      "incorrect"
    ],
    "cue_diffuse": [
      "",
      "incorrect"
    ],
    "cue_instant": [
      "",
      "incorrect"
    ],
    "cue_dendritic": [
      "",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "",
      "incorrect"
    ]
  },
  "protected/b": {
    "observe": [
      "",
      "incorrect"
    ],
    "cue_local": [
      "",
      "incorrect"
    ],
    "cue_diffuse": [
      "",
      "incorrect"
    ],
    "cue_instant": [
      "",
      "incorrect"
    ],
    "cue_dendritic": [
      "",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "",
      "incorrect"
    ]
  },
  "protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065": {
    "observe": [
      "Person 4.",
      "incorrect"
    ],
    "cue_local": [
      "Person 4.",
      "incorrect"
    ],
    "cue_diffuse": [
      "Person 4.",
      "incorrect"
    ],
    "cue_instant": [
      "Agent.",
      "incorrect"
    ],
    "cue_dendritic": [
      "Agent.",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "Person 4.",
      "incorrect"
    ]
  },
  "protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326": {
    "observe": [
      "Person.",
      "incorrect"
    ],
    "cue_local": [
      "Person.",
      "incorrect"
    ],
    "cue_diffuse": [
      "Person.",
      "incorrect"
    ],
    "cue_instant": [
      "Person.",
      "incorrect"
    ],
    "cue_dendritic": [
      "Person.",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "Person.",
      "incorrect"
    ]
  },
  "protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac": {
    "observe": [
      "",
      "incorrect"
    ],
    "cue_local": [
      "",
      "incorrect"
    ],
    "cue_diffuse": [
      "",
      "incorrect"
    ],
    "cue_instant": [
      "",
      "incorrect"
    ],
    "cue_dendritic": [
      "",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "",
      "incorrect"
    ]
  },
  "protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d": {
    "observe": [
      "Agent..",
      "incorrect"
    ],
    "cue_local": [
      "Agent..",
      "incorrect"
    ],
    "cue_diffuse": [
      "Agent..",
      "incorrect"
    ],
    "cue_instant": [
      "Agent..",
      "incorrect"
    ],
    "cue_dendritic": [
      "Agent..",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "Agent..",
      "incorrect"
    ]
  },
  "train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a": {
    "observe": [
      "Agent.",
      "incorrect"
    ],
    "cue_local": [
      "Agent.",
      "incorrect"
    ],
    "cue_diffuse": [
      "Agent.",
      "incorrect"
    ],
    "cue_instant": [
      "Agent.",
      "incorrect"
    ],
    "cue_dendritic": [
      "Agent.",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "Agent.",
      "incorrect"
    ]
  },
  "train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13": {
    "observe": [
      "Person 2.",
      "correct"
    ],
    "cue_local": [
      "Person 2.",
      "correct"
    ],
    "cue_diffuse": [
      "Person 2.",
      "correct"
    ],
    "cue_instant": [
      "Person 2.",
      "correct"
    ],
    "cue_dendritic": [
      "Person 2.",
      "correct"
    ],
    "cue_dendritic_diffuse": [
      "Person 2.",
      "correct"
    ]
  },
  "train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e": {
    "observe": [
      "Agent..",
      "incorrect"
    ],
    "cue_local": [
      "Agent..",
      "incorrect"
    ],
    "cue_diffuse": [
      "Agent..",
      "incorrect"
    ],
    "cue_instant": [
      "Agent..",
      "incorrect"
    ],
    "cue_dendritic": [
      "Agent..",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "Agent..",
      "incorrect"
    ]
  },
  "train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb": {
    "observe": [
      "Person 4.",
      "correct"
    ],
    "cue_local": [
      "Person 4.",
      "correct"
    ],
    "cue_diffuse": [
      "Person 4.",
      "correct"
    ],
    "cue_instant": [
      "Person 4.",
      "correct"
    ],
    "cue_dendritic": [
      "Person 4.",
      "correct"
    ],
    "cue_dendritic_diffuse": [
      "Person 4.",
      "correct"
    ]
  }
}
```

### replication

```json
{
  "protected/a": {
    "observe": [
      ".",
      "incorrect"
    ],
    "cue_local": [
      ".",
      "incorrect"
    ],
    "cue_diffuse": [
      ".",
      "incorrect"
    ],
    "cue_instant": [
      ".",
      "incorrect"
    ],
    "cue_dendritic": [
      ".",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      ".",
      "incorrect"
    ]
  },
  "protected/b": {
    "observe": [
      ".",
      "incorrect"
    ],
    "cue_local": [
      ".",
      "incorrect"
    ],
    "cue_diffuse": [
      ".",
      "incorrect"
    ],
    "cue_instant": [
      ".",
      "incorrect"
    ],
    "cue_dendritic": [
      ".",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      ".",
      "incorrect"
    ]
  },
  "protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065": {
    "observe": [
      "Person..",
      "incorrect"
    ],
    "cue_local": [
      "Person..",
      "incorrect"
    ],
    "cue_diffuse": [
      "Person..",
      "incorrect"
    ],
    "cue_instant": [
      "Person..",
      "incorrect"
    ],
    "cue_dendritic": [
      "Person..",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "Person..",
      "incorrect"
    ]
  },
  "protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326": {
    "observe": [
      "Person.",
      "unavailable"
    ],
    "cue_local": [
      "Person.",
      "unavailable"
    ],
    "cue_diffuse": [
      "Person.",
      "unavailable"
    ],
    "cue_instant": [
      "Person.",
      "unavailable"
    ],
    "cue_dendritic": [
      "Person.",
      "unavailable"
    ],
    "cue_dendritic_diffuse": [
      "Person.",
      "unavailable"
    ]
  },
  "protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac": {
    "observe": [
      "Person.",
      "unavailable"
    ],
    "cue_local": [
      "Person.",
      "unavailable"
    ],
    "cue_diffuse": [
      "Person.",
      "unavailable"
    ],
    "cue_instant": [
      "Person..",
      "incorrect"
    ],
    "cue_dendritic": [
      "Person..",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "Person.",
      "unavailable"
    ]
  },
  "protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d": {
    "observe": [
      "Agent.",
      "unavailable"
    ],
    "cue_local": [
      "Agent.",
      "unavailable"
    ],
    "cue_diffuse": [
      "Agent.",
      "unavailable"
    ],
    "cue_instant": [
      "Agent.",
      "unavailable"
    ],
    "cue_dendritic": [
      "Agent.",
      "unavailable"
    ],
    "cue_dendritic_diffuse": [
      "Agent.",
      "unavailable"
    ]
  },
  "train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a": {
    "observe": [
      "Agent.",
      "unavailable"
    ],
    "cue_local": [
      "Agent.",
      "unavailable"
    ],
    "cue_diffuse": [
      "Agent.",
      "unavailable"
    ],
    "cue_instant": [
      "Agent.",
      "unavailable"
    ],
    "cue_dendritic": [
      "Agent.",
      "unavailable"
    ],
    "cue_dendritic_diffuse": [
      "Agent.",
      "unavailable"
    ]
  },
  "train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13": {
    "observe": [
      "Person 2",
      "unavailable"
    ],
    "cue_local": [
      "Person 2",
      "unavailable"
    ],
    "cue_diffuse": [
      "Person 2",
      "unavailable"
    ],
    "cue_instant": [
      "Person 2",
      "unavailable"
    ],
    "cue_dendritic": [
      "Person 2",
      "unavailable"
    ],
    "cue_dendritic_diffuse": [
      "Person 2",
      "unavailable"
    ]
  },
  "train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e": {
    "observe": [
      "Agent..",
      "incorrect"
    ],
    "cue_local": [
      "Agent..",
      "incorrect"
    ],
    "cue_diffuse": [
      "Agent.",
      "unavailable"
    ],
    "cue_instant": [
      "Agent..",
      "incorrect"
    ],
    "cue_dendritic": [
      "Agent..",
      "incorrect"
    ],
    "cue_dendritic_diffuse": [
      "Agent.",
      "unavailable"
    ]
  },
  "train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb": {
    "observe": [
      "Person 4.",
      "unavailable"
    ],
    "cue_local": [
      "Person 4.",
      "unavailable"
    ],
    "cue_diffuse": [
      "Person 4.",
      "unavailable"
    ],
    "cue_instant": [
      "Person 4.",
      "unavailable"
    ],
    "cue_dendritic": [
      "Person 4.",
      "unavailable"
    ],
    "cue_dendritic_diffuse": [
      "Person 4.",
      "unavailable"
    ]
  }
}
```
