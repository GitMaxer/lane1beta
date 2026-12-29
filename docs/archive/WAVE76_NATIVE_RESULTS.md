# Wave76 native results — 2026-12-29

Commit `8d7bdd02c6e25bb84fa28f415a75dc041384ea08`; [Actions run 52575903287](https://github.com/GitMaxer/lane1beta/actions/runs/52575903287). Both jobs succeeded: primary 162679873400 (123 contracts + full native experiment, 371.93 s); replication 162679873989 (123 + full experiment, 619.40 s). Both ZIP SHA-256 verified: primary 18169220847 `36641144da95b82cedb1b2b47cc7e4500af0086b73fe5641931279d70e914d10`; replication 18169806949 `8b88ed5eb972537bafe485b12d15b2d277a37fe922af4bc846222e459c4ab42f`. Physical 6800 ticks each, executed evaluation 11854 / 13340. Both MATCHED_CUE_FACTORIAL, passive observer identity true. No release.

Source JSON: `arms.fixed.cue_excitability.experiment.capacity_branches.paced_post_coverage.aging_factorial`, specifically `cue_probe.histories`, `cue_probe.within_history`, `arms.selective_ff_*.clock` and `paired_mass.selective_ff`. Counts of contacts per comparator call are occurrences, not distinct contacts.

| Intact history | Primary | Replication |
|---|---:|---:|
| Certified contacts | 82 | 58 |
| Tracked presentation write occurrences | 85 | 61 |
| Unique presentation IDs | 6 | 6 |
| Shared qualified contacts | 3 | 3 |
| Mixed-origin qualified contacts | 82 | 58 |
| Unrecognized contact occurrences train / protected (all execution passive) | 5084 / 6396 | 4060 / 5452 |
| Retained / reversed recognized occurrences | 0 / 0 | 0 / 0 |
| Weighted source signal (train / protected) | 0 / 0 | 0 / 0 |
| Source-blind instant gained spikes train / protected (same current state) | 1 / 5 | 3 / 3 |
| Source-blind instant vs passive aligned changed emitted spike observations | 3 | 33 |
| Source-blind instant vs passive raw score changes | 5 | 16 |
| Origin pool / competition / matched represented dose | 0 / 0 / 0 | 0 / 0 / 0 |
| Competition vs matched nominal matched rows | 120/120 | 168/168 |
| Competition vs matched positive nominal matched rows | 0 | 0 |
| Train exact passive and all origin modes | 3/4 | 2/4 |
| Protected exact passive and all origin modes | 0/6 | 0/6 |

Paired reversal: all contacts also unrecognized, identical zero source and zero modulation; zero-dose identity on both histories. No test of competition at positive dose was realized.

## Root cause localization

| Native selective FF hold | Primary intact | Primary reversed | Replication intact | Replication reversed |
|---|---:|---:|---:|---:|
| Native decay calls | 1024 | 1024 | 1024 | 1024 |
| Slow rate per 1 ms | 0.999998 | 0.999998 | 0.999998 | 0.999998 |
| Observed total slow reservoir L1 movement | 2.043148298 | 2.043042578 | 2.077091064 | 2.076980262 |

Full selected paired slow displacement L1 before / after hold: 0.110893952 / 0.110788232 (primary, 314 changed paired contacts before and after), 0.097988252 / 0.097877450 (replication, 292 before and after). These are the broader paired contacts, not just 82/58 clearance-selected fresh support. Thus exact pre-aging origin references become stale by the known native clock law even though there is represented slow contrast after aging. Wave77 transports both original references through audited native clocks, preserving fail-closed unexplained drift rejection. No evidence yet of exact recall improvement.

## Verbatim native free responses

Actual source responses/status from `arms.selective_ff_{intact,pair_reversed}.cue_reads`. All response/status pairs across history arms (including source-blind instant) match for each mode and seed as verified below.

### primary

Fixture: `{"seeds": [19, 20], "train_families": ["4b800a3fb44e74f73006d3ca79df4f51c258f769059f453bb72672ac0c1eed14", "a51678e1fdade9483d7ec2f139ed4d22c7833a58b08598024acf5da6ae79ae1b"], "train_cases": 4, "protected_cases": 6, "host_seed": 190020, "torch_threads": 1, "python_hashseed": "0"}`

Experiment source anchor SHA: `d606bad83671f445d50cd262816b0064efbe6965cbf5eb40125133f7f1a92f35`

```json
{
  "protected/a": {
    "observe": [
      "",
      "incorrect"
    ],
    "cue_instant": [
      "",
      "incorrect"
    ],
    "cue_origin_pool": [
      "",
      "incorrect"
    ],
    "cue_origin_compete": [
      "",
      "incorrect"
    ],
    "cue_origin_matched": [
      "",
      "incorrect"
    ]
  },
  "protected/b": {
    "observe": [
      "",
      "incorrect"
    ],
    "cue_instant": [
      "",
      "incorrect"
    ],
    "cue_origin_pool": [
      "",
      "incorrect"
    ],
    "cue_origin_compete": [
      "",
      "incorrect"
    ],
    "cue_origin_matched": [
      "",
      "incorrect"
    ]
  },
  "protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065": {
    "observe": [
      "Person 4.",
      "incorrect"
    ],
    "cue_instant": [
      "Person 4.",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Person 4.",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Person 4.",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Person 4.",
      "incorrect"
    ]
  },
  "protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326": {
    "observe": [
      "Person.",
      "incorrect"
    ],
    "cue_instant": [
      "Person.",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Person.",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Person.",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Person.",
      "incorrect"
    ]
  },
  "protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac": {
    "observe": [
      ".",
      "incorrect"
    ],
    "cue_instant": [
      ".",
      "incorrect"
    ],
    "cue_origin_pool": [
      ".",
      "incorrect"
    ],
    "cue_origin_compete": [
      ".",
      "incorrect"
    ],
    "cue_origin_matched": [
      ".",
      "incorrect"
    ]
  },
  "protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d": {
    "observe": [
      "Agent..",
      "incorrect"
    ],
    "cue_instant": [
      "Person",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Agent..",
      "incorrect"
    ]
  },
  "train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a": {
    "observe": [
      "Agent.",
      "incorrect"
    ],
    "cue_instant": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Agent.",
      "incorrect"
    ]
  },
  "train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13": {
    "observe": [
      "Person 2.",
      "correct"
    ],
    "cue_instant": [
      "Person 2.",
      "correct"
    ],
    "cue_origin_pool": [
      "Person 2.",
      "correct"
    ],
    "cue_origin_compete": [
      "Person 2.",
      "correct"
    ],
    "cue_origin_matched": [
      "Person 2.",
      "correct"
    ]
  },
  "train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e": {
    "observe": [
      "Agent 3.",
      "correct"
    ],
    "cue_instant": [
      "Agent 3.",
      "correct"
    ],
    "cue_origin_pool": [
      "Agent 3.",
      "correct"
    ],
    "cue_origin_compete": [
      "Agent 3.",
      "correct"
    ],
    "cue_origin_matched": [
      "Agent 3.",
      "correct"
    ]
  },
  "train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb": {
    "observe": [
      "Person 4.",
      "correct"
    ],
    "cue_instant": [
      "Person 4.",
      "correct"
    ],
    "cue_origin_pool": [
      "Person 4.",
      "correct"
    ],
    "cue_origin_compete": [
      "Person 4.",
      "correct"
    ],
    "cue_origin_matched": [
      "Person 4.",
      "correct"
    ]
  }
}
```

### replication

Fixture: `{"seeds": [29, 30], "train_families": ["4b800a3fb44e74f73006d3ca79df4f51c258f769059f453bb72672ac0c1eed14", "a51678e1fdade9483d7ec2f139ed4d22c7833a58b08598024acf5da6ae79ae1b"], "train_cases": 4, "protected_cases": 6, "host_seed": 290030, "torch_threads": 1, "python_hashseed": "0"}`

Experiment source anchor SHA: `0d7944fda7ecd4926f12e9b1dcfe6b3c24323a8c82f2fe119b6cb6628409f416`

```json
{
  "protected/a": {
    "observe": [
      ".",
      "incorrect"
    ],
    "cue_instant": [
      ".",
      "incorrect"
    ],
    "cue_origin_pool": [
      ".",
      "incorrect"
    ],
    "cue_origin_compete": [
      ".",
      "incorrect"
    ],
    "cue_origin_matched": [
      ".",
      "incorrect"
    ]
  },
  "protected/b": {
    "observe": [
      "Agent.",
      "incorrect"
    ],
    "cue_instant": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Agent.",
      "incorrect"
    ]
  },
  "protected/dev-48ea09fa73bbaaf5280f06a33208f2c58a453959b67a6e3618b31a583f583065": {
    "observe": [
      "Agent.",
      "incorrect"
    ],
    "cue_instant": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Agent.",
      "incorrect"
    ]
  },
  "protected/dev-a8106e554b681c3b3ac917d658e2e3182c2e31d38a56260dc6c9df63a3cf9326": {
    "observe": [
      "Agent..",
      "incorrect"
    ],
    "cue_instant": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Agent..",
      "incorrect"
    ]
  },
  "protected/reserve-15d2e72121be0d83a25b2f6251622cdb6ee0c19c82fe4507109b9708a6065dac": {
    "observe": [
      "Person..",
      "incorrect"
    ],
    "cue_instant": [
      "Person..",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Person..",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Person..",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Person..",
      "incorrect"
    ]
  },
  "protected/reserve-b2b1891c5d2304cb1acde044c3b523c320ec3224e75917222bd90f4431eb2d3d": {
    "observe": [
      "Agent..",
      "incorrect"
    ],
    "cue_instant": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Agent..",
      "incorrect"
    ]
  },
  "train/2c5cb9b1f9d380116e5ee626fc35c77920e401c1dfc99a56b0ea8066cc20211a": {
    "observe": [
      "Agent.",
      "incorrect"
    ],
    "cue_instant": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Agent.",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Agent.",
      "incorrect"
    ]
  },
  "train/e7a9835b861d80e3276acf01a44ff2df46ceee97fdeba023d5f93e26539fad13": {
    "observe": [
      "Person 2.",
      "correct"
    ],
    "cue_instant": [
      "Person 2.",
      "correct"
    ],
    "cue_origin_pool": [
      "Person 2.",
      "correct"
    ],
    "cue_origin_compete": [
      "Person 2.",
      "correct"
    ],
    "cue_origin_matched": [
      "Person 2.",
      "correct"
    ]
  },
  "train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e": {
    "observe": [
      "Agent..",
      "incorrect"
    ],
    "cue_instant": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_pool": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_compete": [
      "Agent..",
      "incorrect"
    ],
    "cue_origin_matched": [
      "Agent..",
      "incorrect"
    ]
  },
  "train/7ff277304bbaaf330292447e303e5b535b497557e605560bc562de5ff8a2a5cb": {
    "observe": [
      "Person 4.",
      "correct"
    ],
    "cue_instant": [
      "Person 4.",
      "correct"
    ],
    "cue_origin_pool": [
      "Person 4.",
      "correct"
    ],
    "cue_origin_compete": [
      "Person 4.",
      "correct"
    ],
    "cue_origin_matched": [
      "Person 4.",
      "correct"
    ]
  }
}
```
