# Frontier 03.3.5 · Terminal teaching

[Design](TERMINAL.md) · [Receipts](terminal.json) · [Original episode](MEASUREMENTS.md)

The benefit criterion was unmet.

Each instance has 18 matched sets. First and Prefix count the first one and two correct IDs of a double request, ignoring termination. Early means correct first word then EOS. Double requires both words then EOS. Complete requires all three responses exact.

| Seed | Arm | Ordinary | Silence | First | Immediate EOS | Early | Prefix | Double | Complete |
|---|---|---|---|---|---|---|---|---|---|
| [1907](decisions-1907.csv) | baseline | 16 | 18 | 16 | 2 | 16 | 0 | 0 | 0 |
| [1907](terminal-1907.csv) | bound | 18 | 18 | 18 | 0 | 18 | 0 | 0 | 0 |
| [1907](terminal-1907.csv) | stock | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| [1908](decisions-1908.csv) | baseline | 18 | 18 | 18 | 0 | 18 | 0 | 0 | 0 |
| [1908](terminal-1908.csv) | bound | 18 | 18 | 18 | 0 | 18 | 0 | 0 | 0 |
| [1908](terminal-1908.csv) | stock | 1 | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| [1909](decisions-1909.csv) | baseline | 18 | 18 | 18 | 0 | 18 | 0 | 0 | 0 |
| [1909](terminal-1909.csv) | bound | 18 | 18 | 18 | 0 | 18 | 0 | 0 | 0 |
| [1909](terminal-1909.csv) | stock | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |

Baseline is the original bound arm. Bound and stock use retrained instances. The next table pairs second decisions only if both emitted the expected first word and both had a second event. Positive margins favor EOS. Delta is the median paired change. Up and Down count strict changes. Repeated cues are dependent.

| Seed | N | Old median | New median | Delta | Up | Down |
|---|---|---|---|---|---|---|
| 1907 | 16 | 2.43982 | 1.15118 | -1.34978 | 0 | 16 |
| 1908 | 18 | 1.15593 | 2.21034 | 1.02865 | 15 | 3 |
| 1909 | 18 | 1.53714 | 1.92234 | 0.10508 | 14 | 4 |
| All | 52 | 1.84898 | 1.85093 | 0.08980 | 29 | 23 |

Within each instance, compare the ordinary and double requests after the same correct first ID and an exact ordinary response. Both must have a second event. The four counts show unequal second-step hashes, margins and decisions. A changed hash only indicates a difference somewhere in the array.

| Seed | Arm | N | Query | Feature | EOS margin | Winner |
|---|---|---|---|---|---|---|
| 1907 | baseline | 16 | 16 | 16 | 16 | 0 |
| 1907 | bound | 18 | 18 | 18 | 18 | 0 |
| 1908 | baseline | 18 | 18 | 18 | 18 | 0 |
| 1908 | bound | 18 | 18 | 18 | 18 | 0 |
| 1909 | baseline | 18 | 18 | 18 | 18 | 0 |
| 1909 | bound | 18 | 18 | 18 | 18 | 0 |

Loss counts original ordinary or silent successes lost. Missing counts teaching calls without a Mesh winner by position out of 180, 180 and 90. Echo lists exact single and double imitation out of nine each. Last three columns cover all 162 recorded responses in the retrained instance, including rechecks.

| Seed | Loss | Missing 1 | Missing 2 | Missing 3 | Raw echo | Assisted echo | Learned EOS | No event | Budget |
|---|---|---|---|---|---|---|---|---|---|
| 1907 | 0 | 9 | 53 | 31 | 6 / 0 | 9 / 0 | 150 | 0 | 12 |
| 1908 | 0 | 16 | 55 | 33 | 6 / 0 | 9 / 0 | 162 | 0 | 0 |
| 1909 | 0 | 9 | 83 | 37 | 7 / 0 | 9 / 0 | 160 | 0 | 2 |
