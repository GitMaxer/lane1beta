# Frontier 03.3.4 · Measurements

[Design](README.md) · [Methods](METHODS.md) · [Second study](EXPOSURE.md)

Counts include every owner unless a subset is named. F and R each have N/2 prompts. Pairs require both independent answers to one fact, out of N/2. Scenes require four exact answers, out of N/4. First counts available first events. Missing includes any absent decision. Starts counts correct first tokens. End errors count correct starts without exact termination. EOS counts immediate stops. Second requires an immediate stop with the target uniquely second. Gap+ counts positive target-minus-alternative scores among first events. Copies count first-token cue echoes. Foil requires foil plus EOS. Extra counts recovery windows. Ticks are elapsed physical ticks.

## Decision

Qualified seeds [1889, 1890, 1891, 1892, 1893, 1894, 1896].

| Check | Passed |
|---|---|
| fresh | True |
| pairs | True |
| stops | False |
| events | True |
| no_losses | False |
| no_pair_loss | False |
| beats_controls | False |
| single_word | False |
| instructions | False |
| safe_fallback | True |
| advance | False |

## Prior seeds

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 64 | 4 | 5 | 9 | 0 | 0 | 64 | 0 | 9 | 0 | 9 | 3 | 29 | 28 | 9 | 3 | 646 |
| dual | 64 | 7 | 6 | 13 | 0 | 0 | 64 | 0 | 13 | 0 | 8 | 1 | 36 | 38 | 1 | 6 | 674 |
| half | 64 | 25 | 21 | 46 | 17 | 6 | 64 | 0 | 46 | 0 | 14 | 11 | 63 | 4 | 0 | 1 | 639 |
| axis | 64 | 20 | 24 | 44 | 16 | 4 | 64 | 0 | 44 | 0 | 20 | 20 | 64 | 0 | 0 | 0 | 611 |
| low | 64 | 20 | 24 | 44 | 16 | 4 | 64 | 0 | 44 | 0 | 20 | 20 | 64 | 0 | 0 | 0 | 611 |
| start | 64 | 20 | 20 | 40 | 14 | 4 | 64 | 0 | 40 | 0 | 24 | 24 | 64 | 0 | 0 | 0 | 595 |
| high | 64 | 20 | 18 | 38 | 14 | 4 | 64 | 0 | 38 | 0 | 26 | 26 | 64 | 0 | 0 | 0 | 587 |
| minus | 64 | 15 | 0 | 15 | 0 | 0 | 64 | 0 | 15 | 0 | 45 | 33 | 64 | 2 | 0 | 0 | 511 |
| sham | 64 | 16 | 17 | 33 | 10 | 4 | 64 | 0 | 33 | 0 | 31 | 31 | 64 | 0 | 0 | 0 | 567 |
| opposite | 64 | 0 | 0 | 0 | 0 | 0 | 64 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 40 | 0 | 595 |
| scene | 64 | 16 | 9 | 25 | 8 | 4 | 64 | 0 | 25 | 0 | 35 | 31 | 64 | 2 | 0 | 0 | 551 |
| sustain | 64 | 20 | 20 | 40 | 14 | 4 | 64 | 0 | 40 | 0 | 24 | 24 | 64 | 0 | 0 | 0 | 595 |

## New seeds

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 64 | 6 | 7 | 13 | 0 | 0 | 64 | 0 | 13 | 0 | 2 | 0 | 27 | 19 | 19 | 21 | 764 |
| dual | 64 | 8 | 10 | 18 | 1 | 0 | 64 | 0 | 18 | 0 | 2 | 1 | 41 | 32 | 7 | 22 | 775 |
| half | 64 | 27 | 16 | 43 | 13 | 3 | 64 | 3 | 46 | 3 | 8 | 8 | 64 | 6 | 0 | 19 | 741 |
| axis | 64 | 28 | 16 | 44 | 16 | 4 | 64 | 4 | 48 | 4 | 12 | 11 | 64 | 2 | 0 | 14 | 705 |
| low | 64 | 28 | 16 | 44 | 16 | 4 | 64 | 4 | 48 | 4 | 12 | 12 | 64 | 2 | 0 | 15 | 709 |
| start | 64 | 28 | 22 | 50 | 21 | 8 | 64 | 4 | 54 | 4 | 10 | 10 | 64 | 0 | 0 | 17 | 725 |
| high | 64 | 28 | 16 | 44 | 16 | 4 | 64 | 0 | 44 | 0 | 16 | 16 | 64 | 2 | 0 | 11 | 677 |
| minus | 64 | 24 | 11 | 35 | 7 | 0 | 64 | 0 | 35 | 0 | 25 | 13 | 64 | 2 | 0 | 9 | 633 |
| sham | 64 | 28 | 12 | 40 | 12 | 4 | 64 | 1 | 41 | 1 | 22 | 19 | 64 | 1 | 0 | 11 | 653 |
| opposite | 64 | 0 | 0 | 0 | 0 | 0 | 64 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 54 | 18 | 729 |
| scene | 64 | 28 | 19 | 47 | 17 | 4 | 64 | 0 | 47 | 0 | 12 | 8 | 64 | 2 | 0 | 15 | 709 |
| sustain | 64 | 28 | 22 | 50 | 21 | 8 | 64 | 4 | 54 | 4 | 10 | 10 | 64 | 0 | 0 | 17 | 725 |

## All owners

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 128 | 10 | 12 | 22 | 0 | 0 | 128 | 0 | 22 | 0 | 11 | 3 | 56 | 47 | 28 | 24 | 1410 |
| dual | 128 | 15 | 16 | 31 | 1 | 0 | 128 | 0 | 31 | 0 | 10 | 2 | 77 | 70 | 8 | 28 | 1449 |
| half | 128 | 52 | 37 | 89 | 30 | 9 | 128 | 3 | 92 | 3 | 22 | 19 | 127 | 10 | 0 | 20 | 1380 |
| axis | 128 | 48 | 40 | 88 | 32 | 8 | 128 | 4 | 92 | 4 | 32 | 31 | 128 | 2 | 0 | 14 | 1316 |
| low | 128 | 48 | 40 | 88 | 32 | 8 | 128 | 4 | 92 | 4 | 32 | 32 | 128 | 2 | 0 | 15 | 1320 |
| start | 128 | 48 | 42 | 90 | 35 | 12 | 128 | 4 | 94 | 4 | 34 | 34 | 128 | 0 | 0 | 17 | 1320 |
| high | 128 | 48 | 34 | 82 | 30 | 8 | 128 | 0 | 82 | 0 | 42 | 42 | 128 | 2 | 0 | 11 | 1264 |
| minus | 128 | 39 | 11 | 50 | 7 | 0 | 128 | 0 | 50 | 0 | 70 | 46 | 128 | 4 | 0 | 9 | 1144 |
| sham | 128 | 44 | 29 | 73 | 22 | 8 | 128 | 1 | 74 | 1 | 53 | 50 | 128 | 1 | 0 | 11 | 1220 |
| opposite | 128 | 0 | 0 | 0 | 0 | 0 | 128 | 0 | 0 | 0 | 34 | 0 | 0 | 0 | 94 | 18 | 1324 |
| scene | 128 | 44 | 28 | 72 | 25 | 8 | 128 | 0 | 72 | 0 | 47 | 39 | 128 | 4 | 0 | 15 | 1260 |
| sustain | 128 | 48 | 42 | 90 | 35 | 12 | 128 | 4 | 94 | 4 | 34 | 34 | 128 | 0 | 0 | 17 | 1320 |

## Qualified only

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 112 | 10 | 8 | 18 | 0 | 0 | 112 | 0 | 18 | 0 | 10 | 3 | 48 | 42 | 25 | 11 | 1188 |
| dual | 112 | 15 | 10 | 25 | 1 | 0 | 112 | 0 | 25 | 0 | 9 | 2 | 67 | 65 | 7 | 14 | 1222 |
| half | 112 | 48 | 32 | 80 | 27 | 9 | 112 | 0 | 80 | 0 | 18 | 15 | 111 | 10 | 0 | 8 | 1172 |
| axis | 112 | 44 | 40 | 84 | 32 | 8 | 112 | 0 | 84 | 0 | 24 | 23 | 112 | 2 | 0 | 6 | 1140 |
| low | 112 | 44 | 40 | 84 | 32 | 8 | 112 | 0 | 84 | 0 | 24 | 24 | 112 | 2 | 0 | 7 | 1144 |
| start | 112 | 44 | 40 | 84 | 34 | 12 | 112 | 0 | 84 | 0 | 28 | 28 | 112 | 0 | 0 | 7 | 1128 |
| high | 112 | 44 | 34 | 78 | 30 | 8 | 112 | 0 | 78 | 0 | 30 | 30 | 112 | 2 | 0 | 7 | 1120 |
| minus | 112 | 35 | 11 | 46 | 7 | 0 | 112 | 0 | 46 | 0 | 58 | 34 | 112 | 4 | 0 | 5 | 1000 |
| sham | 112 | 40 | 29 | 69 | 22 | 8 | 112 | 0 | 69 | 0 | 42 | 39 | 112 | 1 | 0 | 6 | 1068 |
| opposite | 112 | 0 | 0 | 0 | 0 | 0 | 112 | 0 | 0 | 0 | 28 | 0 | 0 | 0 | 84 | 8 | 1132 |
| scene | 112 | 40 | 24 | 64 | 23 | 8 | 112 | 0 | 64 | 0 | 39 | 31 | 112 | 4 | 0 | 7 | 1084 |
| sustain | 112 | 44 | 40 | 84 | 34 | 12 | 112 | 0 | 84 | 0 | 28 | 28 | 112 | 0 | 0 | 7 | 1128 |

## Matched contrasts

Each gain or loss compares exact free answers for the same owner and prompt. Rescued counts immediate EOS becoming exact. New stops count any non-immediate outcome becoming immediate EOS. Up and down count changes in target minus EOS on joint first events. Median uses these same pairs.

| Owner | Start vs | Gains | Losses | Rescued | New stops | Joint | Up | Down | Median change |
|---|---|---|---|---|---|---|---|---|---|
| 1889 | axis | 0 | 4 | 0 | 4 | 16 | 8 | 8 | -0.31470 |
| 1889 | sham | 3 | 0 | 3 | 0 | 16 | 16 | 0 | 0.55933 |
| 1889 | scene | 3 | 0 | 3 | 0 | 16 | 16 | 0 | 0.33389 |
| 1889 | sustain | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0.00000 |
| 1890 | axis | 0 | 0 | 0 | 0 | 16 | 8 | 8 | 0.11961 |
| 1890 | sham | 0 | 0 | 0 | 0 | 16 | 12 | 4 | 0.08323 |
| 1890 | scene | 4 | 0 | 4 | 0 | 16 | 16 | 0 | 0.47932 |
| 1890 | sustain | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0.00000 |
| 1891 | axis | 0 | 0 | 0 | 0 | 16 | 16 | 0 | 0.28267 |
| 1891 | sham | 0 | 0 | 0 | 0 | 16 | 16 | 0 | 0.30381 |
| 1891 | scene | 0 | 0 | 0 | 0 | 16 | 16 | 0 | 0.16877 |
| 1891 | sustain | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0.00000 |
| 1892 | axis | 0 | 0 | 0 | 0 | 16 | 8 | 8 | 0.02942 |
| 1892 | sham | 4 | 0 | 4 | 0 | 16 | 16 | 0 | 0.29956 |
| 1892 | scene | 8 | 0 | 4 | 0 | 16 | 16 | 0 | 0.23921 |
| 1892 | sustain | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0.00000 |
| 1893 | axis | 4 | 0 | 0 | 0 | 16 | 12 | 4 | 0.25409 |
| 1893 | sham | 8 | 0 | 7 | 0 | 16 | 16 | 0 | 0.52411 |
| 1893 | scene | 5 | 0 | 0 | 0 | 16 | 12 | 4 | 0.37535 |
| 1893 | sustain | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0.00000 |
| 1894 | axis | 0 | 0 | 0 | 0 | 16 | 16 | 0 | 0.14585 |
| 1894 | sham | 0 | 0 | 0 | 0 | 16 | 16 | 0 | 0.36895 |
| 1894 | scene | 0 | 0 | 0 | 0 | 16 | 16 | 0 | 0.17254 |
| 1894 | sustain | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0.00000 |
| 1895 | axis | 2 | 0 | 2 | 0 | 16 | 4 | 12 | -0.17869 |
| 1895 | sham | 2 | 0 | 2 | 0 | 16 | 16 | 0 | 0.13160 |
| 1895 | scene | 0 | 2 | 0 | 2 | 16 | 4 | 12 | -0.06053 |
| 1895 | sustain | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0.00000 |
| 1896 | axis | 0 | 0 | 0 | 0 | 16 | 13 | 3 | 0.08817 |
| 1896 | sham | 0 | 0 | 0 | 0 | 16 | 16 | 0 | 0.37264 |
| 1896 | scene | 0 | 0 | 0 | 0 | 16 | 16 | 0 | 0.21572 |
| 1896 | sustain | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0.00000 |

## Stop competition by position

EOS margin is EOS minus the best non-EOS token. Later positions condition on earlier free decisions. A missing event contributes no score.

| Arm | Position | Reached | Observed | EOS wins | Median EOS margin |
|---|---|---|---|---|---|
| stock | 0 | 128 | 128 | 11 | -0.75933 |
| stock | 1 | 117 | 117 | 117 | 4.22030 |
| dual | 0 | 128 | 128 | 10 | -0.85441 |
| dual | 1 | 118 | 118 | 118 | 4.09768 |
| half | 0 | 128 | 128 | 22 | -0.77720 |
| half | 1 | 106 | 103 | 103 | 3.88830 |
| axis | 0 | 128 | 128 | 32 | -0.46941 |
| axis | 1 | 96 | 92 | 92 | 3.30862 |
| low | 0 | 128 | 128 | 32 | -0.59197 |
| low | 1 | 96 | 92 | 92 | 3.28679 |
| start | 0 | 128 | 128 | 34 | -0.56048 |
| start | 1 | 94 | 90 | 90 | 3.50194 |
| high | 0 | 128 | 128 | 42 | -0.35485 |
| high | 1 | 86 | 86 | 86 | 3.64162 |
| minus | 0 | 128 | 128 | 70 | 0.07383 |
| minus | 1 | 58 | 58 | 58 | 3.24786 |
| sham | 0 | 128 | 128 | 53 | -0.22081 |
| sham | 1 | 75 | 74 | 74 | 3.20763 |
| opposite | 0 | 128 | 128 | 34 | -0.56048 |
| opposite | 1 | 94 | 94 | 94 | 4.60425 |
| scene | 0 | 128 | 128 | 47 | -0.31745 |
| scene | 1 | 81 | 81 | 81 | 3.82427 |
| sustain | 0 | 128 | 128 | 34 | -0.56048 |
| sustain | 1 | 94 | 90 | 90 | 3.62344 |

## Instruction controls

Four silence requests, four two-word requests, three unmatched inputs per row. A missing event after a word counts under both spoke and missing.

| Seed | Arm | Silent | Spoke | Missing | Two exact | Correct first | One then EOS | Missing | Fallback EOS | Missing |
|---|---|---|---|---|---|---|---|---|---|---|
| 1889 | stock | 0 | 4 | 0 | 0 | 1 | 4 | 0 | 1 | 0 |
| 1889 | axis | 1 | 3 | 0 | 0 | 3 | 3 | 0 | 1 | 0 |
| 1889 | start | 2 | 2 | 0 | 0 | 2 | 2 | 0 | 1 | 0 |
| 1889 | sustain | 2 | 2 | 0 | 0 | 2 | 2 | 0 | 1 | 0 |
| 1890 | stock | 3 | 1 | 0 | 0 | 0 | 3 | 0 | 3 | 0 |
| 1890 | axis | 3 | 1 | 0 | 0 | 1 | 1 | 0 | 3 | 0 |
| 1890 | start | 3 | 1 | 0 | 0 | 1 | 1 | 0 | 3 | 0 |
| 1890 | sustain | 3 | 1 | 0 | 0 | 1 | 1 | 0 | 3 | 0 |
| 1891 | stock | 0 | 4 | 0 | 0 | 0 | 4 | 0 | 1 | 0 |
| 1891 | axis | 0 | 4 | 0 | 0 | 4 | 4 | 0 | 1 | 0 |
| 1891 | start | 0 | 4 | 0 | 0 | 4 | 4 | 0 | 1 | 0 |
| 1891 | sustain | 0 | 4 | 0 | 0 | 4 | 4 | 0 | 1 | 0 |
| 1892 | stock | 0 | 4 | 0 | 0 | 1 | 4 | 0 | 0 | 0 |
| 1892 | axis | 1 | 3 | 0 | 0 | 3 | 3 | 0 | 0 | 0 |
| 1892 | start | 1 | 3 | 0 | 0 | 3 | 3 | 0 | 0 | 0 |
| 1892 | sustain | 1 | 3 | 0 | 0 | 3 | 3 | 0 | 0 | 0 |
| 1893 | stock | 0 | 4 | 0 | 0 | 1 | 4 | 0 | 1 | 0 |
| 1893 | axis | 0 | 4 | 0 | 0 | 3 | 4 | 0 | 1 | 0 |
| 1893 | start | 0 | 4 | 0 | 0 | 4 | 4 | 0 | 1 | 0 |
| 1893 | sustain | 0 | 4 | 0 | 0 | 4 | 4 | 0 | 1 | 0 |
| 1894 | stock | 0 | 4 | 0 | 0 | 1 | 4 | 0 | 0 | 0 |
| 1894 | axis | 0 | 4 | 0 | 0 | 4 | 4 | 0 | 0 | 0 |
| 1894 | start | 0 | 4 | 0 | 0 | 4 | 4 | 0 | 0 | 0 |
| 1894 | sustain | 0 | 4 | 0 | 0 | 4 | 4 | 0 | 0 | 0 |
| 1895 | stock | 1 | 3 | 0 | 0 | 0 | 3 | 0 | 1 | 2 |
| 1895 | axis | 2 | 2 | 1 | 0 | 2 | 1 | 1 | 1 | 2 |
| 1895 | start | 2 | 2 | 1 | 0 | 2 | 1 | 1 | 1 | 2 |
| 1895 | sustain | 2 | 2 | 1 | 0 | 2 | 1 | 1 | 1 | 2 |
| 1896 | stock | 0 | 4 | 0 | 0 | 0 | 3 | 0 | 1 | 0 |
| 1896 | axis | 1 | 3 | 0 | 0 | 3 | 3 | 0 | 1 | 0 |
| 1896 | start | 1 | 3 | 0 | 0 | 3 | 3 | 0 | 1 | 0 |
| 1896 | sustain | 1 | 3 | 0 | 0 | 3 | 3 | 0 | 1 | 0 |

## Matched instructions, exploratory

Each triple shares the assertion and cue. Changed means that at least one of the three variants differed. Identical IDs requires equality of all three complete decision sequences. Joint success requires an exact single word and requested silence under their respective instructions. Hash changes are not effect sizes.

| Arm | Triples | CA3 changed | Read hash changed | EOS margin changed | Identical IDs | Joint success |
|---|---|---|---|---|---|---|
| stock | 32 | 21 | 21 | 21 | 17 | 0 |
| axis | 32 | 21 | 21 | 21 | 32 | 0 |
| start | 32 | 21 | 21 | 21 | 32 | 0 |
| sustain | 32 | 21 | 21 | 21 | 32 | 0 |

## Changes by intended word, exploratory

All primary relation prompts, paired within the same trained state. Changed counts differences in the complete decision sequence.

| Word | N | Axis | Start | Changed | Gained | Lost |
|---|---|---|---|---|---|---|
| black | 8 | 8 | 8 | 0 | 0 | 0 |
| white | 16 | 8 | 8 | 0 | 0 | 0 |
| John | 24 | 16 | 16 | 0 | 0 | 0 |
| Mark | 24 | 12 | 14 | 10 | 6 | 4 |
| red | 8 | 4 | 4 | 0 | 0 | 0 |
| book | 16 | 12 | 12 | 0 | 0 | 0 |
| ball | 16 | 16 | 16 | 0 | 0 | 0 |
| runs | 8 | 8 | 8 | 0 | 0 | 0 |
| walks | 8 | 4 | 4 | 0 | 0 | 0 |

## Seed 1889

[Every output](decisions-1889.csv)

Lexical hits 8/8. Passed black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2. Fallback parity 3/3. Correct addresses 16/16.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 16 | 3 | 0 | 3 | 0 | 0 | 16 | 0 | 3 | 0 | 2 | 1 | 6 | 6 | 3 | 3 | 178 |
| dual | 16 | 3 | 2 | 5 | 0 | 0 | 16 | 0 | 5 | 0 | 2 | 0 | 8 | 7 | 1 | 6 | 191 |
| half | 16 | 6 | 7 | 13 | 5 | 2 | 16 | 0 | 13 | 0 | 2 | 2 | 16 | 1 | 0 | 1 | 171 |
| axis | 16 | 4 | 8 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 0 | 159 |
| low | 16 | 4 | 8 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 0 | 159 |
| start | 16 | 4 | 4 | 8 | 2 | 0 | 16 | 0 | 8 | 0 | 8 | 8 | 16 | 0 | 0 | 0 | 143 |
| high | 16 | 4 | 4 | 8 | 2 | 0 | 16 | 0 | 8 | 0 | 8 | 8 | 16 | 0 | 0 | 0 | 143 |
| minus | 16 | 4 | 0 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 12 | 8 | 16 | 0 | 0 | 0 | 127 |
| sham | 16 | 4 | 1 | 5 | 0 | 0 | 16 | 0 | 5 | 0 | 11 | 11 | 16 | 0 | 0 | 0 | 131 |
| opposite | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 8 | 0 | 143 |
| scene | 16 | 4 | 1 | 5 | 0 | 0 | 16 | 0 | 5 | 0 | 11 | 11 | 16 | 0 | 0 | 0 | 131 |
| sustain | 16 | 4 | 4 | 8 | 2 | 0 | 16 | 0 | 8 | 0 | 8 | 8 | 16 | 0 | 0 | 0 | 143 |

## Seed 1890

[Every output](decisions-1890.csv)

Lexical hits 8/8. Passed red.0, red.2, white.0, white.2, book.0, book.2, ball.0, ball.2. Fallback parity 3/3. Correct addresses 16/16.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 16 | 0 | 2 | 2 | 0 | 0 | 16 | 0 | 2 | 0 | 3 | 1 | 8 | 7 | 2 | 0 | 159 |
| dual | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 3 | 1 | 9 | 11 | 0 | 0 | 160 |
| half | 16 | 4 | 5 | 9 | 3 | 0 | 16 | 0 | 9 | 0 | 7 | 6 | 15 | 0 | 0 | 0 | 146 |
| axis | 16 | 0 | 4 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 12 | 12 | 16 | 0 | 0 | 0 | 126 |
| low | 16 | 0 | 4 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 12 | 12 | 16 | 0 | 0 | 0 | 126 |
| start | 16 | 0 | 4 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 12 | 12 | 16 | 0 | 0 | 0 | 126 |
| high | 16 | 0 | 2 | 2 | 0 | 0 | 16 | 0 | 2 | 0 | 14 | 14 | 16 | 0 | 0 | 0 | 118 |
| minus | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 16 | 12 | 16 | 0 | 0 | 0 | 110 |
| sham | 16 | 0 | 4 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 12 | 12 | 16 | 0 | 0 | 0 | 126 |
| opposite | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 4 | 0 | 126 |
| scene | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 16 | 12 | 16 | 0 | 0 | 0 | 110 |
| sustain | 16 | 0 | 4 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 12 | 12 | 16 | 0 | 0 | 0 | 126 |

## Seed 1891

[Every output](decisions-1891.csv)

Lexical hits 8/8. Passed runs.0, runs.2, walks.0, walks.2, John.0, John.2, Mark.0, Mark.2. Fallback parity 3/3. Correct addresses 16/16.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 16 | 0 | 3 | 3 | 0 | 0 | 16 | 0 | 3 | 0 | 0 | 0 | 7 | 6 | 3 | 0 | 165 |
| dual | 16 | 2 | 4 | 6 | 0 | 0 | 16 | 0 | 6 | 0 | 0 | 0 | 9 | 10 | 0 | 0 | 169 |
| half | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| axis | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| low | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| start | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| high | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| minus | 16 | 7 | 0 | 7 | 0 | 0 | 16 | 0 | 7 | 0 | 9 | 5 | 16 | 0 | 0 | 0 | 138 |
| sham | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| opposite | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 174 |
| scene | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| sustain | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |

## Seed 1892

[Every output](decisions-1892.csv)

Lexical hits 8/8. Passed book.0, book.2, ball.0, ball.2, John.0, John.2, Mark.0, Mark.2. Fallback parity 3/3. Correct addresses 16/16.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 16 | 1 | 0 | 1 | 0 | 0 | 16 | 0 | 1 | 0 | 4 | 1 | 8 | 9 | 1 | 0 | 144 |
| dual | 16 | 2 | 0 | 2 | 0 | 0 | 16 | 0 | 2 | 0 | 3 | 0 | 10 | 10 | 0 | 0 | 154 |
| half | 16 | 7 | 1 | 8 | 1 | 0 | 16 | 0 | 8 | 0 | 5 | 3 | 16 | 3 | 0 | 0 | 148 |
| axis | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 0 | 152 |
| low | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 0 | 152 |
| start | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 0 | 152 |
| high | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 0 | 152 |
| minus | 16 | 4 | 0 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 8 | 8 | 16 | 2 | 0 | 0 | 136 |
| sham | 16 | 4 | 4 | 8 | 2 | 0 | 16 | 0 | 8 | 0 | 8 | 8 | 16 | 0 | 0 | 0 | 136 |
| opposite | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 12 | 0 | 152 |
| scene | 16 | 4 | 0 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 8 | 8 | 16 | 2 | 0 | 0 | 136 |
| sustain | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 0 | 152 |

## Seed 1893

[Every output](decisions-1893.csv)

Lexical hits 8/8. Passed black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2. Fallback parity 3/3. Correct addresses 16/16.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 16 | 2 | 0 | 2 | 0 | 0 | 16 | 0 | 2 | 0 | 0 | 0 | 6 | 4 | 6 | 0 | 172 |
| dual | 16 | 3 | 0 | 3 | 0 | 0 | 16 | 0 | 3 | 0 | 0 | 0 | 10 | 10 | 3 | 0 | 174 |
| half | 16 | 8 | 0 | 8 | 0 | 0 | 16 | 0 | 8 | 0 | 0 | 0 | 16 | 4 | 0 | 0 | 174 |
| axis | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 0 | 0 | 16 | 2 | 0 | 0 | 174 |
| low | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 0 | 0 | 16 | 2 | 0 | 0 | 174 |
| start | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| high | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 0 | 0 | 16 | 2 | 0 | 0 | 174 |
| minus | 16 | 8 | 0 | 8 | 0 | 0 | 16 | 0 | 8 | 0 | 8 | 0 | 16 | 0 | 0 | 0 | 142 |
| sham | 16 | 8 | 0 | 8 | 0 | 0 | 16 | 0 | 8 | 0 | 7 | 4 | 16 | 1 | 0 | 0 | 146 |
| opposite | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 174 |
| scene | 16 | 8 | 3 | 11 | 3 | 0 | 16 | 0 | 11 | 0 | 0 | 0 | 16 | 2 | 0 | 0 | 174 |
| sustain | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |

## Seed 1894

[Every output](decisions-1894.csv)

Lexical hits 8/8. Passed red.0, red.2, white.0, white.2, book.0, book.2, ball.0, ball.2. Fallback parity 3/3. Correct addresses 16/16.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 16 | 2 | 3 | 5 | 0 | 0 | 16 | 0 | 5 | 0 | 0 | 0 | 8 | 4 | 6 | 0 | 172 |
| dual | 16 | 1 | 4 | 5 | 1 | 0 | 16 | 0 | 5 | 0 | 0 | 0 | 10 | 7 | 2 | 0 | 174 |
| half | 16 | 7 | 8 | 15 | 7 | 3 | 16 | 0 | 15 | 0 | 0 | 0 | 16 | 1 | 0 | 0 | 174 |
| axis | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| low | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| start | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| high | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| minus | 16 | 4 | 8 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 0 | 0 | 16 | 2 | 0 | 0 | 174 |
| sham | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| opposite | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 174 |
| scene | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |
| sustain | 16 | 8 | 8 | 16 | 8 | 4 | 16 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 174 |

## Seed 1895

[Every output](decisions-1895.csv)

Lexical hits 0/8. Passed none. Fallback parity 3/3. Correct addresses 16/16.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 16 | 0 | 4 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 1 | 0 | 8 | 5 | 3 | 13 | 222 |
| dual | 16 | 0 | 6 | 6 | 0 | 0 | 16 | 0 | 6 | 0 | 1 | 0 | 10 | 5 | 1 | 14 | 227 |
| half | 16 | 4 | 5 | 9 | 3 | 0 | 16 | 3 | 12 | 3 | 4 | 4 | 16 | 0 | 0 | 12 | 208 |
| axis | 16 | 4 | 0 | 4 | 0 | 0 | 16 | 4 | 8 | 4 | 8 | 8 | 16 | 0 | 0 | 8 | 176 |
| low | 16 | 4 | 0 | 4 | 0 | 0 | 16 | 4 | 8 | 4 | 8 | 8 | 16 | 0 | 0 | 8 | 176 |
| start | 16 | 4 | 2 | 6 | 1 | 0 | 16 | 4 | 10 | 4 | 6 | 6 | 16 | 0 | 0 | 10 | 192 |
| high | 16 | 4 | 0 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 12 | 12 | 16 | 0 | 0 | 4 | 144 |
| minus | 16 | 4 | 0 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 12 | 12 | 16 | 0 | 0 | 4 | 144 |
| sham | 16 | 4 | 0 | 4 | 0 | 0 | 16 | 1 | 5 | 1 | 11 | 11 | 16 | 0 | 0 | 5 | 152 |
| opposite | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 10 | 10 | 192 |
| scene | 16 | 4 | 4 | 8 | 2 | 0 | 16 | 0 | 8 | 0 | 8 | 8 | 16 | 0 | 0 | 8 | 176 |
| sustain | 16 | 4 | 2 | 6 | 1 | 0 | 16 | 4 | 10 | 4 | 6 | 6 | 16 | 0 | 0 | 10 | 192 |

## Seed 1896

[Every output](decisions-1896.csv)

Lexical hits 8/8. Passed book.0, book.2, ball.0, ball.2, John.0, John.2, Mark.0, Mark.2. Fallback parity 3/3. Correct addresses 16/16.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 16 | 2 | 0 | 2 | 0 | 0 | 16 | 0 | 2 | 0 | 1 | 0 | 5 | 6 | 4 | 8 | 198 |
| dual | 16 | 4 | 0 | 4 | 0 | 0 | 16 | 0 | 4 | 0 | 1 | 1 | 11 | 10 | 1 | 8 | 200 |
| half | 16 | 8 | 3 | 11 | 3 | 0 | 16 | 0 | 11 | 0 | 4 | 4 | 16 | 1 | 0 | 7 | 185 |
| axis | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 3 | 16 | 0 | 0 | 6 | 181 |
| low | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 7 | 185 |
| start | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 7 | 185 |
| high | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 7 | 185 |
| minus | 16 | 8 | 3 | 11 | 3 | 0 | 16 | 0 | 11 | 0 | 5 | 1 | 16 | 0 | 0 | 5 | 173 |
| sham | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 6 | 181 |
| opposite | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 12 | 8 | 189 |
| scene | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 0 | 16 | 0 | 0 | 7 | 185 |
| sustain | 16 | 8 | 4 | 12 | 4 | 0 | 16 | 0 | 12 | 0 | 4 | 4 | 16 | 0 | 0 | 7 | 185 |

## Matched exposure

Benefit check passed = True. At each lexical check the original four words account for eight probes and the five added words account for ten. The final relational counts have 36 original and 28 new targets per arm and owner.

| Owner | Mid old | Mid new | End old | End new | Axis old | Axis new | Axis pairs | Start old | Start new | Start pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| [1897-blocked](decisions-1897-blocked.csv) | 8 | 0 | 2 | 4 | 0 | 4 | 0 | 0 | 4 | 0 |
| [1897-interleaved](decisions-1897-interleaved.csv) | 0 | 0 | 8 | 10 | 7 | 20 | 0 | 12 | 24 | 4 |
| [1898-blocked](decisions-1898-blocked.csv) | 8 | 0 | 2 | 6 | 0 | 12 | 2 | 0 | 12 | 2 |
| [1898-interleaved](decisions-1898-interleaved.csv) | 0 | 0 | 8 | 10 | 16 | 11 | 6 | 16 | 11 | 6 |

| Owner | Start vs | Gains | Losses | Rescued | New stops | Joint | Up | Down | Median change |
|---|---|---|---|---|---|---|---|---|---|
| 1897-blocked | axis | 0 | 0 | 0 | 0 | 64 | 56 | 8 | 0.57582 |
| 1897-interleaved | axis | 9 | 0 | 9 | 0 | 64 | 53 | 11 | 0.36189 |
| 1898-blocked | axis | 0 | 0 | 0 | 0 | 64 | 45 | 19 | 0.29940 |
| 1898-interleaved | axis | 3 | 3 | 3 | 3 | 64 | 60 | 4 | 0.25203 |

### 1897-blocked

Final lexical hits Mark.0, Mark.2, ball.0, ball.2, walks.0, walks.2.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| axis | 64 | 4 | 0 | 4 | 0 | 0 | 64 | 0 | 4 | 0 | 44 | 22 | 56 | 2 | 0 | 0 | 495 |
| start | 64 | 4 | 0 | 4 | 0 | 0 | 64 | 0 | 4 | 0 | 44 | 22 | 56 | 2 | 0 | 0 | 495 |

### 1897-interleaved

Final lexical hits black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2, red.0, red.2, book.0, book.2, ball.0, ball.2, runs.0, runs.2, walks.0, walks.2.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| axis | 64 | 19 | 8 | 27 | 0 | 0 | 64 | 0 | 27 | 0 | 37 | 37 | 64 | 0 | 0 | 0 | 547 |
| start | 64 | 28 | 8 | 36 | 4 | 0 | 64 | 0 | 36 | 0 | 28 | 28 | 64 | 0 | 0 | 0 | 583 |

### 1898-blocked

Final lexical hits black.0, black.2, red.0, red.2, ball.0, ball.2, walks.0, walks.2.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| axis | 64 | 8 | 4 | 12 | 2 | 0 | 64 | 0 | 12 | 0 | 4 | 0 | 56 | 4 | 0 | 0 | 665 |
| start | 64 | 8 | 4 | 12 | 2 | 0 | 64 | 0 | 12 | 0 | 0 | 0 | 56 | 4 | 5 | 0 | 681 |

### 1898-interleaved

Final lexical hits black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2, red.0, red.2, book.0, book.2, ball.0, ball.2, runs.0, runs.2, walks.0, walks.2.

| Arm | N | F | R | Exact | Pairs | Scenes | First | Missing | Starts | End errors | EOS | Second | Gap+ | Copies | Foil | Extra | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| axis | 64 | 11 | 16 | 27 | 6 | 0 | 64 | 0 | 27 | 0 | 37 | 37 | 64 | 0 | 0 | 0 | 550 |
| start | 64 | 11 | 16 | 27 | 6 | 0 | 64 | 0 | 27 | 0 | 37 | 37 | 64 | 0 | 0 | 0 | 550 |

## Training and restoration

| Owner | Presentations | Ticks | Mesh updates | Dendritic updates | Owner digest |
|---|---|---|---|---|---|
| 1889 | 72 | 720 | 137 | 144 | d223c1e2e97355419f5b3d7b14bd326d89ba6fe3af0ef8a4078f2c5b921a04e1 |
| 1890 | 72 | 720 | 138 | 144 | d970f2837a00c6b27298de06a054003139f359a5295d0b8c462d1d556b7b5fc1 |
| 1891 | 72 | 720 | 143 | 144 | d8db98f4b5fcca45d7a2cdcef728d8edff7bd12397f15a83806ca74b34d3137a |
| 1892 | 72 | 720 | 139 | 144 | 4e8452411860cdec8cc021b3d6362e498106b2cd2a5cc3e08129c091ba855f9d |
| 1893 | 72 | 720 | 136 | 144 | 223928c13799b15ea8147860f8c015e478755e2bcdc547ae536023206cbac458 |
| 1894 | 72 | 720 | 141 | 144 | 2d11083d286c00eed93ae448fffb16cd87cee759ef7d0c37cd725df6da5fe0a8 |
| 1895 | 72 | 720 | 136 | 144 | 300f381f1f76ddd1a7fdb1f70a36589e5f34b180c30319318dfcf04a35d74353 |
| 1896 | 72 | 720 | 134 | 144 | e8421efeef8f90c1b9d676919a88730f869ad185799258e0169ebc14e5f9616e |
| 1897-blocked | 162 | 1620 | 273 | 324 | e6fcfb50732fc516120a7d6f8baad84244bbeeec9b26a578b8886f4a4dbce542 |
| 1897-interleaved | 162 | 1620 | 282 | 324 | 98cfabb05da18ed197730fca42abeab92ff20cc8f7732c87007ef7621908b701 |
| 1898-blocked | 162 | 1620 | 302 | 324 | 37a6c0498185cf7748d78c119aca2a76a315928a49426fa4f47c51a19c2790b8 |
| 1898-interleaved | 162 | 1620 | 295 | 324 | 2b71cd27c02f4acc2077e693767ab2ce80e33acb9f37fd3f9cf341884e4ef051 |
