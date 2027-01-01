# AGN-2 — Contact-conditioned low-rank GOA before physical projection

**Статус:** компонентный opt-in кандидат; отрицательное решение о native-подключении. Проверен actual native `DendriticTree.step` → `USNeuronPool.step` → `CorticalSynapticMesh.integrate` из `blue_nkb3_test/ziwago`, source tree pinned by parent to multidimensional `8325e88`. AGNEncoder/ContactProjector from exact `blue_contact_native/upstream/`. Нет изменений `HKB`, `ASAP`, `MESH`, `SLL`, `Flat` или native defaults. Пользовательский полноценный receiver/Colab не был доступен; семантическая генерация и EOS не квалифицированы. Все данные — controlled synthetic AGN sources, действительно пропущенные через нативную физиологию из точного runtime, не доказательство языкового обучения.

## Механизм

Ранее CCLO (`2d5a19d`) меняет native branch weight orientation **после** компрессии, в retained contact space. Новый GOA меняет только branch-local representation **до** fixed physical projection. Зафиксированы действительный native mask, `P_b` balanced ContactProjector (orthonormal rows), `W_b` native contact template; ни один байт native W не записывается. `u_b = normalize(P_b^T W_b)`, `h_b ∈ ker(P_b)`, `||h||=1`, `u⊥h`. Одна 2D Givens rotation на lane: `R x = x + ((cosθ-1)(u·x)+sinθ(h·x))u + ((cosθ-1)(h·x)-sinθ(u·x))h`. Полный 64D norm математически сохраняется; реальные физические contact norms отдельно согласуются. Это единственный rank-2 map на lane, не dense 64² operator, не дополнительное дерево, не изменение role anchor. После `P_b` компонент `h` действительно невидим, поэтому **добавляется информация из nullspace до необратимой компрессии**, а не перераспределяются уже доступные contacts. Фиксированный W и P не изменяются.

Учебное наблюдение — пара из фактически предъявленных role-swapped AGN frames, после завершения собственного независимого настоящего batch component window. Известна только correspondence pair (не правильная роль или токен); learner не использует labels или decoder. `d=x0−x1`, `m=(x0+x1)/2`, `N=I−P^TP`. Structural direction `ΣN(d)(u·d) − .25 N(m)(u·m)` уменьшает midpoint nuisance; energy arm `ΣN(x)(u·x)`; random uses fixed-seed nullspace direction; event arm structural weighted by observed actual branch-voltage contrast, **only if measured local plateau differs**. No pseudo event from raw voltage. Branch plateau context/cascade can reflect remote influence; gate is not proof of local causal attribution. `h` direction is fitted only after prior completed observations. First θ=.30, second `h` moves along unit tangent by .20 radians, θ remains constant; exact arm support/angle matched by intersection of causal eligible proposals, including degenerate tangent abstentions. Inactive lane returns zero; direct context lane (no observed structural difference in role-swap pairs) never rotates. Native `W`, `P`, masks and branch dimensions unchanged.

`Receipt.owner`, strict increasing `ordinal`, unique `pair_key`, finite measured gap and bool event; ordinal is abstract settled observation sequence, **not fabricated a native tick**. Scope checks validate local receipt shape/order; do not authenticate external provenance, create lease or imply real-time global chronology. Native physics was run as independent batch samples from reset state, not Flat lifetime. No direct source/human target metadata is injected into the learner. Actual role identities appear only in independent offline centroid evaluation.

## Experiment

Four independent ordinary seeds 18013,18017,18023,18029: each has 8 entities with AGN encoding, role-swap pairs sourced by disjoint ordered combinations. A/B training 32 pairs each, CAL32, HELD40; shared entities intentional, held *combinations* disjoint, not held entities/new language. A→B is adaptation across disjoint observed source groups; only A/B baseline physical observations fit each model. CAL frozen for old retention. For stage-wise HELD geometric role readouts, CAL centroids independently fitted per stage (same CAL samples, no held). New retention metric holds *A* calibration frozen while applying B transform to A; only old previously correct role predictions count retained. Every stage uses same native tissue initialization, native W fixed and checked. Actual raw `raw_branch_in` captured from native source line via prior exact `trace_tree`; real branch voltages, conductance, spikes/MESH separately measured. No synthetic raw replacement. Native component runs T8, 128 soma neurons, one MESH zone, stochastic/background Poisson disabled, tonic 1.5 fixed across all arms. Physical sample-ticks and batch step calls distinguished.

Matched dose: actual full 64-budget, all 7 admitted logical branches; per branch common minimum across **all** arms and **both** A/B frozen snapshots and nominal cap .25/√7, no contact amplification. FP32 represented dose error <=3.393e−8 ordinary. Same exact contact support per presented sample across arms, fixed vs random/energy/structural and event. There are 6 updated lanes in all non-abstention ordinary arms (direct context unchanged). All equal θ=.30 and `Δh` angle=.20 rad. Fixed baseline no change intentional. No actual local plateau differing in ordinary training pairs; event abstains exactly (not equal update-dose inference, not counted as learned improvement).

### Ordinary held results (4 seeds, 960 role assignments / 160 role-swap pairs)

| arm | raw roles A/B | actual branch_v roles A/B | branch pair normalized median A/B | conductance roles A/B | retained branch / conductance old A |
|---|---:|---:|---:|---:|---:|
| fixed |255/255|262/262|.3495/.3495|244/244|233/233 · 180/180|
| random |257/259|267/270|.3431/.3437|243/242|221/223 · 179/180|
| energy |256/259|269/265|.4297/.4350|252/253|228/230 · 173/176|
| structural |262/260|275/271|.4460/.4499|245/244|227/232 · 173/181|
| event (abstained) |255/255|262/262|.3495/.3495|244/244|233/233 · 180/180|

Raw and branch are all **160/160 pair distinct for every arm**; structural separation stronger in this fixture, but increased geometric distance is not new distinguishability. Moderate branch role-centroid gain is not robust through conductance, where energy-only comparator is stronger. Frozen CAL retention worsens: structural loses 5/232 branch role predictions and 8/181 conductance; no successful old semantic answer claimed. Native spike activity does occur, but **identical patterns for role-swaps**: actual 81,920 nonzero soma entries across 320 held samples per arm; zero distinct paired spike or MESH paths, no combo-exact or meaningful native token interpretation. Offline role score on these identical traces is merely class imbalance. No event-conditioned improvement can be inferred.

### Eventful stress (two fresh seeds 18031,18041)

Exploratory source-only preflight on first ordinary A panel at input scales1/2/4/8/16 found branch plateau differences at 8 and 16. Confirmatory fresh seeds fixed ×16 for all lanes and base; dose cap scales proportionally (.25×16/√7), no amplification relative to actual chart norm, no changes to native W / threshold / chemistry. **Out-of-standard amplitude stress**, not proposed operating point. Actual confirmed local plateau differences 57 across A/B source pairs. Exact matched event admission across event/event_random/event_energy, including one branch degenerate tangent skipped by all. Seed18031 A activates4 lanes, B has5 accumulated; seed18041 A2, B3. Actual matched physical dose <=5.285e−7. Somatic role contrast pairs still zero despite nonzero soma spikes (40,960 held entries/arm).

| arm | actual branch roles A/B (480) | branch normalized median A/B | conductance roles A/B (480) | fixed-A-CAL old branch retained |
|---|---:|---:|---:|---:|
| fixed |135/135|.3797/.3797|96/96|95/95|
| structural |131/133|.4722/.4818|98/103|91/94|
| energy |136/135|.4600/.4713|92/98|91/93|
| event |134/129|.4366/.4503|103/101|86/90|
| event-random |132/132|.3831/.3827|96/96|93/93|
| event-energy |134/132|.4081/.4107|104/100|88/91|

The strict event-conditioned candidate gains branch contrast magnitude, not robust role performance or retention. It does not consistently beat matched event-energy and event-random controls. **NO-GO** for automatic event-oriented GOA in native defaults. The reduced representation's remaining issue is physical expression and structural separation vs semantic generalization, not proof of decoder deficiency.

## Computation and engineering

Train `N x` implemented independently from actual sparse signed bins (one nonzero entry per P column) using bincount; never retain dense P. Branch-local working arrays 15,464 B in final code (u/h/stats, angle/counters, bins/weights and immutable 512B `Pu` cache). Prior run receipts reported 14,952B before cache; bookkeeping note corrects final cache-only change. Existing ContactProjector storage and Python seen-source set excluded (set grows with source count; production requires authenticated monotonic receipt or bounded retention). Explicit per-rotated-lane R apply: two 64D dot products plus two scaled-vector corrections ≈256 multiplies +254 add/sub plus small scalar reductions, much smaller than dense64², but not free vs fixed sparse projection. No decoder width change.

A fused path `P_b R_b x = P_b x + [(cosθ−1)(Pu·Px)+sinθ(h·x)]Pu` preserves access to **original nullspace coordinate h·x**, hence preprojection GOA mathematically, not CCLO postprojection of truncated input. `Pu` cached; need only 64D h dot + local-width dot and correction, no explicit 64D rotated vector allocation. `fused_full_budget` is limited to complete budget and unity branch energy, intentionally not used in measured physical experiment. 64/64 actual AGN frames on fresh bench seed18053 achieved exact FP32 parity with public native projector. CPU Python arithmetic microbenchmark (12 interleaved repetitions of 64 frames): median stock ~130.8µs/frame, explicit ~205.3µs, fused ~79.3µs. **Not a fair native speed comparison**: fused path has restricted ABI and avoids general energy/budget handling; actual physiology overhead not benchmarked. No GPU or Colab available. Fused cache/validation-only code changes after experiments leave explicit tested path unchanged; tests verify exact formulas. No claim about deployment runtime.

Final qualified component receipts: ordinary 70,656 sample-ticks / 1,024 batched actual step calls, stress 48,640 / 704; totals **119,296 independent component sample-ticks / 1,728 actual batched tree+pool+MESH steps** (plus exploratory/debug repeats excluded). Local branch event stress physically measured, no native event invented. 6/6 regressions; no source W mutation, support and orthogonality checks; actual native source pins in `INPUT_SHA256SUMS`.

## Reproduction

Run in parent directory with exact `blue_nkb3_test/ziwago`, `blue_contact_native`, and `blue_wave_deps` present. The actual component entry point is `Tissue.tick` using `DendriticTree.step`, `USNeuronPool.step`, `CorticalSynapticMesh.integrate`. This is not the full user's Flat/Colab pipeline and could not verify native learned multi-token receiver or learned EOS. Parent independently runs full CI; do not conflate.

```sh
export PYTHONPATH="$PWD/blue_wave_deps:$PWD/blue_nkb3_test:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for s in 18013 18017 18023 18029; do python -B agn2_goa/run.py --seed "$s" --output "agn2_goa/$s.json"; done
for s in 18031 18041; do python -B agn2_goa/run.py --seed "$s" --scale 16 --output "agn2_goa/stress_$s.json"; done
python -B agn2_goa/bench_fused.py --output agn2_goa/FUSED.json
python -B agn2_goa/aggregate.py
(cd agn2_goa && python -B -m unittest -v test_goa.py)
```

All rows and aggregates included, no raw physiological traces or weights published. `SHA256SUMS` exact artifact manifest. Measured timing non-deterministic; reproducible numerical criteria. Keep optional interface disabled and investigate physical coding at branch-to-soma boundary and genuinely qualified receiver before claiming knowledge improvement.
