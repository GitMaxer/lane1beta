# Frontier 03.3.6 · Native measurements

[Primary](README.md) · [Replication](TRANSFER.md) · [Machine-readable results](audit.json)

## Primary words

Each condition includes 54 matched sets across three instances. All exact responses require an observed EOS. Stock has no access to the supplied facts. Joint requires both the ordinary word and silence. Complete also requires the double.

| Condition | Arm | Ordinary | Silence | Joint | First | Second event | Prefix | Double | Complete | Fallback /12 |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | stock | 1 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |
| reference | bound | 54 | 54 | 54 | 54 | 54 | 0 | 0 | 0 | 12 |
| credit | stock | 1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |
| credit | bound | 54 | 54 | 54 | 54 | 54 | 5 | 5 | 5 | 12 |
| focus | stock | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |
| focus | bound | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 12 |
| combined | stock | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |
| combined | bound | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 12 |
| recovery | stock | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |
| recovery | bound | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 12 |

The next rows show exact doubles on the same prompts. The last three columns count complete triples by source role. Each role has 18 opportunities per condition.

| Condition | Bound | Quiet | Roll | Hold | Person | Color | Object |
|---|---|---|---|---|---|---|---|
| reference | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| credit | 5 | 0 | 0 | 5 | 1 | 0 | 4 |
| focus | 54 | 0 | 0 | 31 | 18 | 18 | 18 |
| combined | 54 | 0 | 1 | 34 | 18 | 18 | 18 |
| recovery | 54 | 0 | 1 | 24 | 18 | 18 | 18 |

### Decision checks

Paired margin compares the second target against EOS on the intersection with a correct first ID and a second event in both conditions. Show the median paired change. Lost ordinary and silent items are counted separately, without cancelling gains.

| Change | Base | Seed | Net | Gains | Losses | Lost ordinary | Lost silence | Matched | Margin change | Up | Unmet across seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| credit | reference | 1910 | 0 | 0 | 0 | 0 | 0 | 18 | 1.3662 | 15 | roles |
| credit | reference | 1911 | 4 | 4 | 0 | 0 | 0 | 18 | 0.8034 | 18 | roles |
| credit | reference | 1912 | 1 | 1 | 0 | 0 | 0 | 18 | 1.0417 | 16 | roles |
| focus | reference | 1910 | 18 | 18 | 0 | 0 | 0 | 18 | 4.4071 | 18 | passed |
| focus | reference | 1911 | 18 | 18 | 0 | 0 | 0 | 18 | 3.0347 | 18 | passed |
| focus | reference | 1912 | 18 | 18 | 0 | 0 | 0 | 18 | 3.2399 | 18 | passed |
| combined | reference | 1910 | 18 | 18 | 0 | 0 | 0 | 18 | 5.3323 | 18 | passed |
| combined | reference | 1911 | 18 | 18 | 0 | 0 | 0 | 18 | 4.2072 | 18 | passed |
| combined | reference | 1912 | 18 | 18 | 0 | 0 | 0 | 18 | 3.9110 | 18 | passed |
| recovery | combined | 1910 | 0 | 0 | 0 | 0 | 0 | 18 | -0.1525 | 7 | improved |
| recovery | combined | 1911 | 0 | 0 | 0 | 0 | 0 | 18 | -0.0083 | 9 | improved |
| recovery | combined | 1912 | 0 | 0 | 0 | 0 | 0 | 18 | 0.5470 | 16 | improved |

| Seed | Credit | Credit with focus | Focus | Focus with credit | Interaction |
|---|---|---|---|---|---|
| 1910 | 0 | 0 | 18 | 18 | 0 |
| 1911 | 4 | 0 | 18 | 14 | -4 |
| 1912 | 1 | 0 | 18 | 17 | -1 |

### Teaching

First is the first word of either response. Stop and continue are both at position two. Terminal is EOS after two words. Rank and margin against the best other token use only eventful calls. Missing counts calls with no Mesh winner. Delta sums the norms of actual projector writes. Extra and recovered refer to training windows.

| Mode | Phase | N | Missing | Updates | Correct | EOS | Rank | Margin | Credit ticks | Delta | Extra | Recovered |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | first | 540 | 34 | 506 | 232 | 238 | 2.0000 | -0.2137 | 2024 | 160.9945 | 0 | 0 |
| reference | stop | 270 | 103 | 167 | 163 | 163 | 1.0000 | 3.7803 | 668 | 31.5632 | 0 | 0 |
| reference | continue | 270 | 92 | 178 | 9 | 159 | 3.0000 | -3.0701 | 712 | 68.5857 | 0 | 0 |
| reference | terminal | 270 | 108 | 162 | 150 | 150 | 1.0000 | 2.8517 | 648 | 34.7331 | 0 | 0 |
| credit | first | 540 | 27 | 513 | 266 | 192 | 1.0000 | 0.0437 | 2052 | 155.5683 | 0 | 0 |
| credit | stop | 270 | 96 | 174 | 164 | 164 | 1.0000 | 2.2294 | 696 | 21.2932 | 0 | 0 |
| credit | continue | 270 | 65 | 205 | 39 | 132 | 3.0000 | -1.4687 | 820 | 108.6932 | 0 | 0 |
| credit | terminal | 270 | 89 | 181 | 154 | 154 | 1.0000 | 2.2974 | 724 | 41.3268 | 0 | 0 |
| focus | first | 540 | 38 | 502 | 262 | 228 | 1.0000 | 0.2027 | 2008 | 149.9213 | 0 | 0 |
| focus | stop | 270 | 78 | 192 | 190 | 190 | 1.0000 | 8.8914 | 768 | 14.7604 | 0 | 0 |
| focus | continue | 270 | 69 | 201 | 72 | 124 | 2.0000 | -0.8918 | 804 | 65.2636 | 0 | 0 |
| focus | terminal | 270 | 95 | 175 | 153 | 153 | 1.0000 | 3.0312 | 700 | 37.2099 | 0 | 0 |
| combined | first | 540 | 30 | 510 | 290 | 208 | 1.0000 | 0.5631 | 2040 | 143.1760 | 0 | 0 |
| combined | stop | 270 | 74 | 196 | 193 | 193 | 1.0000 | 7.2619 | 784 | 10.9507 | 0 | 0 |
| combined | continue | 270 | 70 | 200 | 105 | 86 | 1.0000 | 0.2429 | 800 | 85.1274 | 0 | 0 |
| combined | terminal | 270 | 93 | 177 | 151 | 151 | 1.0000 | 2.3795 | 708 | 41.0549 | 0 | 0 |
| recovery | first | 540 | 37 | 503 | 291 | 198 | 1.0000 | 0.7817 | 2012 | 136.8167 | 0 | 0 |
| recovery | stop | 270 | 21 | 249 | 246 | 246 | 1.0000 | 7.3908 | 1236 | 11.4208 | 81 | 60 |
| recovery | continue | 270 | 22 | 248 | 142 | 97 | 1.0000 | 1.2170 | 1160 | 95.5837 | 64 | 42 |
| recovery | terminal | 270 | 74 | 196 | 179 | 179 | 1.0000 | 2.4202 | 784 | 39.9834 | 0 | 0 |

Median cosine with the current query before rotation, after rotation and after temporal encoding. Gain sums the effective learning rates of applied writes.

| Mode | Phase | Before | After | Encoded | Gain |
|---|---|---|---|---|---|
| reference | stop | 0.3583 | 0.3583 | 0.3593 | 31.6528 |
| reference | continue | 0.6153 | 0.6153 | 0.6114 | 33.6996 |
| credit | stop | 0.3583 | 0.3583 | 0.3593 | 16.4782 |
| credit | continue | 0.6153 | 0.6153 | 0.6118 | 57.5330 |
| focus | stop | 0.3583 | 0.9778 | 0.9779 | 35.8595 |
| focus | continue | 0.6135 | 0.9857 | 0.9856 | 37.7094 |
| combined | stop | 0.3584 | 0.9778 | 0.9779 | 18.3585 |
| combined | continue | 0.6122 | 0.9856 | 0.9852 | 55.8918 |
| recovery | stop | 0.3583 | 0.9778 | 0.9779 | 23.0184 |
| recovery | continue | 0.6136 | 0.9857 | 0.9858 | 68.5823 |

Each five-wave interval includes 135 scheduled requests per target type. Teacher ranks are measured before the corresponding write.

| Mode | Phase | Waves | Updates | Correct | EOS | Rank | Margin |
|---|---|---|---|---|---|---|---|
| reference | stop | 1–5 | 111 | 108 | 108 | 1.0000 | 4.7349 |
| reference | stop | 6–10 | 56 | 55 | 55 | 1.0000 | 2.5966 |
| reference | continue | 1–5 | 118 | 0 | 113 | 4.0000 | -4.8915 |
| reference | continue | 6–10 | 60 | 9 | 46 | 2.5000 | -1.1812 |
| credit | stop | 1–5 | 117 | 110 | 110 | 1.0000 | 2.9912 |
| credit | stop | 6–10 | 57 | 54 | 54 | 1.0000 | 1.2734 |
| credit | continue | 1–5 | 125 | 1 | 108 | 4.0000 | -3.1030 |
| credit | continue | 6–10 | 80 | 38 | 24 | 2.0000 | -0.0338 |
| focus | stop | 1–5 | 110 | 108 | 108 | 1.0000 | 8.9530 |
| focus | stop | 6–10 | 82 | 82 | 82 | 1.0000 | 8.8693 |
| focus | continue | 1–5 | 122 | 3 | 114 | 2.0000 | -3.2724 |
| focus | continue | 6–10 | 79 | 69 | 10 | 1.0000 | 1.4664 |
| combined | stop | 1–5 | 115 | 112 | 112 | 1.0000 | 7.1932 |
| combined | stop | 6–10 | 81 | 81 | 81 | 1.0000 | 7.4485 |
| combined | continue | 1–5 | 117 | 22 | 86 | 2.0000 | -1.7159 |
| combined | continue | 6–10 | 83 | 83 | 0 | 1.0000 | 2.7550 |
| recovery | stop | 1–5 | 130 | 127 | 127 | 1.0000 | 7.2881 |
| recovery | stop | 6–10 | 119 | 119 | 119 | 1.0000 | 7.4337 |
| recovery | continue | 1–5 | 131 | 25 | 97 | 2.0000 | -1.6354 |
| recovery | continue | 6–10 | 117 | 117 | 0 | 1.0000 | 2.9113 |

### Individual instances

Each bound row partitions 18 double requests. First miss combines missing or wrong first words. End miss combines missing EOS and an extra word after a correct prefix. Rank and advantage are medians on second events with a correct first ID. Runner-up counts intended words ranked second after EOS.

| Speech | Immediate | First miss | No second | Early EOS | Wrong second | End miss | Exact | Events | Runner-up | Rank | Advantage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [1910-reference](receipts/1910-reference-speech.csv) | 0 | 0 | 0 | 17 | 1 | 0 | 0 | 18 | 8 | 3.0000 | -2.6866 |
| [1911-reference](receipts/1911-reference-speech.csv) | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 18 | 4 | 4.0000 | -1.6737 |
| [1912-reference](receipts/1912-reference-speech.csv) | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 18 | 8 | 3.0000 | -1.9577 |
| [1910-credit](receipts/1910-credit-speech.csv) | 0 | 0 | 0 | 17 | 1 | 0 | 0 | 18 | 5 | 3.0000 | -1.2959 |
| [1911-credit](receipts/1911-credit-speech.csv) | 0 | 0 | 0 | 7 | 7 | 0 | 4 | 18 | 2 | 3.0000 | -0.8129 |
| [1912-credit](receipts/1912-credit-speech.csv) | 0 | 0 | 0 | 16 | 1 | 0 | 1 | 18 | 8 | 2.5000 | -0.9119 |
| [1910-focus](receipts/1910-focus-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 1.8736 |
| [1911-focus](receipts/1911-focus-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 1.2923 |
| [1912-focus](receipts/1912-focus-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 1.3721 |
| [1910-combined](receipts/1910-combined-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 2.9329 |
| [1911-combined](receipts/1911-combined-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 2.5764 |
| [1912-combined](receipts/1912-combined-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 1.9074 |
| [1910-recovery](receipts/1910-recovery-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 2.7877 |
| [1911-recovery](receipts/1911-recovery-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 2.6029 |
| [1912-recovery](receipts/1912-recovery-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 2.7348 |

Echo counts are out of nine per column. Finish counts include all 224 free responses per instance. Extra windows are counted on free speech only.

| Learning | Raw one | Raw two | Echo one | Echo two | Learned EOS | Missing event | Budget | Extra windows | Train ticks |
|---|---|---|---|---|---|---|---|---|---|
| [1910-reference](receipts/1910-reference-learning.csv) | 4 | 0 | 9 | 0 | 188 | 18 | 18 | 142 | 2160 |
| [1911-reference](receipts/1911-reference-learning.csv) | 5 | 0 | 9 | 2 | 220 | 0 | 4 | 0 | 2160 |
| [1912-reference](receipts/1912-reference-learning.csv) | 7 | 0 | 9 | 0 | 221 | 0 | 3 | 62 | 2160 |
| [1910-credit](receipts/1910-credit-learning.csv) | 4 | 3 | 9 | 3 | 218 | 0 | 6 | 10 | 2160 |
| [1911-credit](receipts/1911-credit-learning.csv) | 1 | 1 | 9 | 7 | 207 | 0 | 17 | 60 | 2160 |
| [1912-credit](receipts/1912-credit-learning.csv) | 3 | 0 | 9 | 6 | 202 | 8 | 14 | 195 | 2160 |
| [1910-focus](receipts/1910-focus-learning.csv) | 3 | 0 | 9 | 9 | 180 | 0 | 44 | 0 | 2160 |
| [1911-focus](receipts/1911-focus-learning.csv) | 2 | 0 | 9 | 9 | 211 | 0 | 13 | 9 | 2160 |
| [1912-focus](receipts/1912-focus-learning.csv) | 3 | 0 | 9 | 9 | 192 | 0 | 32 | 21 | 2160 |
| [1910-combined](receipts/1910-combined-learning.csv) | 0 | 0 | 9 | 9 | 188 | 20 | 16 | 132 | 2160 |
| [1911-combined](receipts/1911-combined-learning.csv) | 0 | 0 | 9 | 9 | 191 | 0 | 33 | 0 | 2160 |
| [1912-combined](receipts/1912-combined-learning.csv) | 3 | 0 | 9 | 9 | 200 | 0 | 24 | 0 | 2160 |
| [1910-recovery](receipts/1910-recovery-learning.csv) | 2 | 0 | 9 | 9 | 181 | 0 | 43 | 5 | 2360 |
| [1911-recovery](receipts/1911-recovery-learning.csv) | 0 | 0 | 9 | 9 | 189 | 0 | 35 | 0 | 2340 |
| [1912-recovery](receipts/1912-recovery-learning.csv) | 1 | 0 | 9 | 9 | 175 | 0 | 49 | 97 | 2360 |

## Independent words

Each condition includes 54 matched sets across three instances. All exact responses require an observed EOS. Stock has no access to the supplied facts. Joint requires both the ordinary word and silence. Complete also requires the double.

| Condition | Arm | Ordinary | Silence | Joint | First | Second event | Prefix | Double | Complete | Fallback /12 |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | stock | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |
| reference | bound | 50 | 54 | 50 | 50 | 50 | 0 | 0 | 0 | 12 |
| combined | stock | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |
| combined | bound | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 12 |

The next rows show exact doubles on the same prompts. The last three columns count complete triples by source role. Each role has 18 opportunities per condition.

| Condition | Bound | Quiet | Roll | Hold | Person | Color | Object |
|---|---|---|---|---|---|---|---|
| reference | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | 54 | 0 | 0 | 26 | 18 | 18 | 18 |

### Decision checks

Paired margin compares the second target against EOS on the intersection with a correct first ID and a second event in both conditions. Show the median paired change. Lost ordinary and silent items are counted separately, without cancelling gains.

| Change | Base | Seed | Net | Gains | Losses | Lost ordinary | Lost silence | Matched | Margin change | Up | Unmet across seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| combined | reference | 1913 | 18 | 18 | 0 | 0 | 0 | 14 | 4.2405 | 14 | passed |
| combined | reference | 1914 | 18 | 18 | 0 | 0 | 0 | 18 | 4.6192 | 18 | passed |
| combined | reference | 1915 | 18 | 18 | 0 | 0 | 0 | 18 | 3.5065 | 18 | passed |

### Teaching

First is the first word of either response. Stop and continue are both at position two. Terminal is EOS after two words. Rank and margin against the best other token use only eventful calls. Missing counts calls with no Mesh winner. Delta sums the norms of actual projector writes. Extra and recovered refer to training windows.

| Mode | Phase | N | Missing | Updates | Correct | EOS | Rank | Margin | Credit ticks | Delta | Extra | Recovered |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | first | 540 | 25 | 515 | 239 | 249 | 2.0000 | -0.2488 | 2060 | 161.8579 | 0 | 0 |
| reference | stop | 270 | 83 | 187 | 183 | 183 | 1.0000 | 3.4053 | 748 | 34.1634 | 0 | 0 |
| reference | continue | 270 | 95 | 175 | 7 | 157 | 3.0000 | -3.2286 | 700 | 67.9334 | 0 | 0 |
| reference | terminal | 270 | 88 | 182 | 171 | 171 | 1.0000 | 3.2998 | 728 | 37.3679 | 0 | 0 |
| combined | first | 540 | 27 | 513 | 293 | 209 | 1.0000 | 0.6155 | 2052 | 142.2104 | 0 | 0 |
| combined | stop | 270 | 96 | 174 | 171 | 171 | 1.0000 | 7.5762 | 696 | 10.9901 | 0 | 0 |
| combined | continue | 270 | 80 | 190 | 88 | 93 | 2.0000 | -0.2811 | 760 | 83.4490 | 0 | 0 |
| combined | terminal | 270 | 79 | 191 | 163 | 163 | 1.0000 | 2.4240 | 764 | 43.8535 | 0 | 0 |

Median cosine with the current query before rotation, after rotation and after temporal encoding. Gain sums the effective learning rates of applied writes.

| Mode | Phase | Before | After | Encoded | Gain |
|---|---|---|---|---|---|
| reference | stop | 0.3216 | 0.3216 | 0.3205 | 35.3838 |
| reference | continue | 0.6288 | 0.6288 | 0.6299 | 33.1390 |
| combined | stop | 0.3200 | 0.9768 | 0.9764 | 16.4122 |
| combined | continue | 0.6287 | 0.9862 | 0.9858 | 53.3707 |

Each five-wave interval includes 135 scheduled requests per target type. Teacher ranks are measured before the corresponding write.

| Mode | Phase | Waves | Updates | Correct | EOS | Rank | Margin |
|---|---|---|---|---|---|---|---|
| reference | stop | 1–5 | 123 | 120 | 120 | 1.0000 | 4.8444 |
| reference | stop | 6–10 | 64 | 63 | 63 | 1.0000 | 2.2700 |
| reference | continue | 1–5 | 118 | 0 | 112 | 4.0000 | -4.4712 |
| reference | continue | 6–10 | 57 | 7 | 45 | 3.0000 | -1.0148 |
| combined | stop | 1–5 | 113 | 110 | 110 | 1.0000 | 7.4045 |
| combined | stop | 6–10 | 61 | 61 | 61 | 1.0000 | 7.9051 |
| combined | continue | 1–5 | 119 | 18 | 92 | 2.0000 | -1.8962 |
| combined | continue | 6–10 | 71 | 70 | 1 | 1.0000 | 2.3870 |

### Individual instances

Each bound row partitions 18 double requests. First miss combines missing or wrong first words. End miss combines missing EOS and an extra word after a correct prefix. Rank and advantage are medians on second events with a correct first ID. Runner-up counts intended words ranked second after EOS.

| Speech | Immediate | First miss | No second | Early EOS | Wrong second | End miss | Exact | Events | Runner-up | Rank | Advantage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [1913-reference](receipts/1913-reference-speech.csv) | 4 | 0 | 0 | 14 | 0 | 0 | 0 | 14 | 2 | 3.0000 | -2.3346 |
| [1914-reference](receipts/1914-reference-speech.csv) | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 18 | 9 | 2.5000 | -2.0813 |
| [1915-reference](receipts/1915-reference-speech.csv) | 0 | 0 | 0 | 17 | 1 | 0 | 0 | 18 | 7 | 3.0000 | -1.1708 |
| [1913-combined](receipts/1913-combined-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 1.8316 |
| [1914-combined](receipts/1914-combined-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 2.6775 |
| [1915-combined](receipts/1915-combined-speech.csv) | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 1.0000 | 2.3337 |

Echo counts are out of nine per column. Finish counts include all 224 free responses per instance. Extra windows are counted on free speech only.

| Learning | Raw one | Raw two | Echo one | Echo two | Learned EOS | Missing event | Budget | Extra windows | Train ticks |
|---|---|---|---|---|---|---|---|---|---|
| [1913-reference](receipts/1913-reference-learning.csv) | 6 | 0 | 7 | 0 | 224 | 0 | 0 | 0 | 2160 |
| [1914-reference](receipts/1914-reference-learning.csv) | 7 | 0 | 9 | 1 | 218 | 0 | 6 | 51 | 2160 |
| [1915-reference](receipts/1915-reference-learning.csv) | 3 | 0 | 9 | 2 | 201 | 0 | 23 | 123 | 2160 |
| [1913-combined](receipts/1913-combined-learning.csv) | 1 | 0 | 9 | 9 | 199 | 0 | 25 | 0 | 2160 |
| [1914-combined](receipts/1914-combined-learning.csv) | 1 | 0 | 9 | 9 | 209 | 0 | 15 | 30 | 2160 |
| [1915-combined](receipts/1915-combined-learning.csv) | 0 | 0 | 9 | 9 | 148 | 50 | 26 | 216 | 2160 |
