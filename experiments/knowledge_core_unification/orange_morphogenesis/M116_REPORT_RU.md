# M116 — обратное локальное физическое обучение в полном warm Flat
Два независимых warm Flat2×128 256D, seeds86101/107101,
128 warm +3328 full evaluation ticks, 12232 local measurements.
Все **48/48** old held spike/Mesh traces exact по 2×6 вариантам.
Новая held voltage MSE:
| seed | raw compact→inverse | chart inverse/grouped | goal compact→inverse |
|---|---:|---:|---:|
|86101|.1072→.0486|.0526/.0337|.2662→.0573|
|107101|.1964→.0535|.0462/.0462|.4155→.0490|

Native spike Hamming at failure107101 raw .001099→.000610,
goal .001587→.000488; at86101 raw .000366→.000854 (worse),
goal .000732→.000732 unchanged. Chart grouped .000366/.000610.
Physical local inverse credit improves voltage and preserves exact
old traces; output superiority not uniform. No speech claim or
Mesh/logit write. Exact rollback.
`M116_NATIVE_PROTECTED_SOLVE_RESULTS.json`; [HAPT](https://doi.org/10.24432/C54G7M).
