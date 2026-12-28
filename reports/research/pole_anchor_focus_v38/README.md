# V38 — actual selected native pole focus, matched angular sham wins

Started ~01:48 UTC. V33 full-prompt raw transmit changed but actual
training features preserved (dead path). V36 existing ordered native
query prep changed final q/features but no both-order role success.
This phase uses V33's same **target-free** unique repeated BPE anchor
and symmetric context window, but observes the actual native
compute_clause_attractor_poles result (not replacing native CA3
selection or episode IDs). Transform the returned sole native
pole before existing Mesh preparation, with matching angular sham.
Explicit disposable eval-only wrapper removed on exit, no native
source/default update, target label/decoder modification, external
knowledge or state reuse. Verify sent pole hash equals actual final
prepared query hash. Multiple/missing pole abstains; native CA3
telemetry original selection retained.

Two fresh disposable native owners with exact same seeds/tasks
881/883 as V33, all 32 calls single native pole each arm. V33 native
baseline feature hashes independently reproduced16/16. Focus and
angle sham each32/32 applied, actual final query differs32/32 vs
native and training feature hash differs16/16. So intervention NOW
actually reaches physiological decoder-coordinate preparation.
Same full native public BPE, 287 registered columns, 16 teacher
cases and16 heldout per arm. Acquisition 176 actual ticks per arm,
all eventful. 48 actual free rollouts, 420 free ticks, total
948 actual physical ticks; no eventless.

| arm | free exact /16 | first correct /16 | EOS /16 | both orders /8 | invariant first |
|---|---:|---:|---:|---:|---:|
| native |2|8|4|0|8|
| pole focus |8|8|16|0|7|
| equal-angle sham |11|11|16|3|5|

Actual native pole focus repairs EOS/completion here, not role:
focus still 0 both-order pairs. Angular sham is **better** in this
small two-seed panel; generic input geometry/stability, not the
semantic repeated-anchor rule, may explain improvement. Need
independent seeds/multiple angular shams plus equal angle controls
and true paired role task before any promotion. Different final
free tick counts due learned EOS are not performance speed claims.
Four focused tests including anchor/sham, exact prompt binding,
multi-pole refusal, and sent-to-final query check. No language
generalization or G3; no production activation.

    export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m pytest -q tests/test_research_pole_anchor_focus.py tests/test_research_anchor_focus.py
    python tools/probes/deep_research_v_pole_anchor_focus.py --assets /tmp/lane-public-gpt2 --seeds 881 883 --train-count 2 --holdout-count 2 --output-dir /tmp/v38
