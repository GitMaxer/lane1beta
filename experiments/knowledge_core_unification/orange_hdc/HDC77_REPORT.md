# HDC77 — exact byte-plane feature archive, no lossy claim

Ten actual archive arms, 1,648 FP32 physical teacher/free feature rows (516D, 850,368 float cells), all independently matched original native tensor SHA. Raw numeric3,401,472B. Original ordered receipt IDs/source SHA/feature SHAs plus external frame pin and canonical header; decode every exact original float bit, including signed-zero contract. Bounded zlib read, stale/tampered/truncated reject. No live owner/authority or checkpoint.

| codec | numeric payload bytes | total frame bytes | median checked decode/arm |
|---|---:|---:|---:|
|raw|3,401,472|3,597,730|7.5ms|
|zlib plain|2,996,734|3,193,002|23.6ms|
|byte-shuffle + zlib|2,506,350|2,702,648|27.1ms|
|XOR first|2,987,915|3,184,233|23.1ms|
|XOR previous|3,034,786|3,231,094|25.0ms|
|XOR first + shuffle|2,511,540|2,707,938|25.3ms|
|XOR previous + shuffle|2,659,932|2,856,320|28.9ms|
|LZMA ordinary|2,757,112|not framed|not compared|

Best exact simple byte-shuffle+zlib saves 26.3% raw numeric or16.4% vs plain zlib, frame15.4% vs plain zlib; XOR does not improve. More CPU than raw, no whole-runtime/RSS. Useful historical source witness cold transport, not production guard or live checkpoint replacement.
