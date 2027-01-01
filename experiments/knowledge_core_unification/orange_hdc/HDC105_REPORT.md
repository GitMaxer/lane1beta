# HDC105 — many-identity stable sign allocation, synthetic native-mean anchor

12 complete two-seed residual/noise panels, up to 256 identities, four train and two held synthetic observations per identity; base direction anchored to one actual source SHA, no semantic identity inference. Mean and full-row bank64 selection retain earlier masks exactly, same-source Gram exact; physical source registry separate. Median held absolute cross cosine:

| Identities | Fixed random mean / max | Mean-bank mean / max | Full-row bank mean / max |
|---:|---:|---:|---:|
|16|.16950 / .45336|.13943 / .31495|.13890 / .31858|
|64|.16432 / .56199|.15778 / .38673|.15738 / .38601|
|128|.16588 / .56199|.16063 / .41634|.16083 / .41900|
|256|.16529 / .57692|.16297 / .44147|.16330 / .44675|

At256 tail >.10 stays ~60%, fixed p95 .3696→mean-bank .3597; significant max-risk reduction but mean overlap nearly unchanged. Mean-only bank selection ~.159s median cumulative256 vs full row1.98s, same logical 1-byte bank index per source (assuming known deterministic source/seed; real registry overhead excluded). Greedy mean at N64 limited 2 panels lowers mean .163→.134, max .546→.423 but mean-bank max .384 and explicit 65B sign per source. Main discovery: nominal516 dims hide low effective coordinate dimension of actual sparse physical feature. No large native identity capacity claim; HDC108 structured energy-spreading orthogonal basis tests this cause.
