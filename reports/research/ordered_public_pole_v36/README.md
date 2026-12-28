# V36 — actual native ordered-pole preparation vs angular control

Started ~01:43 UTC. Following V33 dead full-prompt raw path, use
existing native consistent and angle_control query-preparation modes,
no new implementation/decoder/default hook. Observe actual
_prepare_language_query q hash, returned native pole count and
physical prep ticks on independent public-BPE teacher and free
acquisitions, all normal native actual generation. Same V29 paired
same-BPE-bag role task, old stage, 2 train/2 holdout families,
fresh full native owners 941/947. All 32 calls per arm single pole.
Ordered and angle-control q hashes each differ from native on
32/32 calls, consistent vs angle final q hashes identical32/32;
actual independently acquired teacher feature hashes differ from
native16/16 and between consistent/angle16/16. The preparation
route now reaches the real decoder coordinates, unlike V33.

| mode | old exact /16 | first correct /16 | learned EOS /16 | both orders /8 | invariant first |
|---|---:|---:|---:|---:|---:|
| native |1|8|2|0|8|
| consistent |5|7|13|0|6|
| angle control |5|7|14|0|6|

Both ordered arms improve completion/EOS but no paired role success,
and correct first-token count decreases. No evidence that matching
prep pole to final chosen pole beats the matched-angle control here.
Each arm paid176 actual teacher ticks incl exploratory costs;
free ticks native170/consistent137/angle134 (generation ends early
on learned EOS, not speedup). 48 actual free rollouts, zero eventless.
Total actual physical ticks: 3×176+170+137+134
=969. No G3 or general language transfer. Strict actual generation
and complete owner rollback, no altered native source. Next V38
explicit label-free repeated anchor at returned *actual* selected
pole, before existing Mesh prep (disposable research only).

    export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python tools/probes/deep_research_v_ordered_public_pole.py --assets /tmp/lane-public-gpt2 --seeds 941 947 --train-count 2 --holdout-count 2 --output-dir /tmp/v36

No new fit of target-bearing binding or external decoder.
