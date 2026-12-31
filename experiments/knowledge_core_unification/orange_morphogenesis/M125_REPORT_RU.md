# M125 — наблюдаемая привязка cue к самостоятельно найденным физическим областям
Замороженный M124 paired signature model обучается только на
измерениях. 18 authored activity phrase families: 3 FIT формы, 2 CAL,
HELD seen/anchor-overlap/disjoint synonym. Это paired authored
cooccurrence, не записанная человеческая речь. Lexical model видит
только native 64D BPE position_map и observed stable physical
cluster/embedding (не action ID в качестве цели). Сравнение
learned ridge, cosine nearest and token-overlap. Strict CAL threshold
требует zero bad incl authored unsupported OOD. Независимые
participants и phrase strings held.

3 панели, 864 held recordings на phrase condition, 690 stable paired
physical domains. Unqualified good (stable correct) и strict
qualified good/wrong:
| method | seen | anchor | synonym | qualified seen G/W | qualified anchor G/W | qualified synonym G/W |
|---|---:|---:|---:|---:|---:|---:|
|ridge|383|96|50|0/0|0/0|0/0|
|cosine|488|197|140|43/21|0/0|0/0|
|token|488|451|201|12/4|12/4|0/0|

Mean same-action token overlap 1.0 / .456 / .05.
Ridge refused all under strict independent CAL; cosine and token
qualify on only one split and still fail held optimality (21 and
4 wrong seen respectively). OOD accepted cosine1/36, token0/36,
ridge0/36. **Autonomous semantic generalization not proved**;
strict synonym success 0/864 on every arm. Real physical stability
not equivalent to lexical semantic category. M130 tests set-valued
candidate retrieval instead of forced unique answer.
`M125_CUE_GROUNDING_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
