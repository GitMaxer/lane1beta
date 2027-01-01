# Locked expert-bank research reproduction

The detached worker scripts retain their original sibling research directory names. Rather than modify preregistered modules/hashes, this harness copies exact known source modules and locked policy JSON into a temporary original-layout workspace. It does not modify any published evidence or source file. In repository root:

```
python -m experiments.knowledge_core_unification.purple_hkb_repro_jan01.repro matrix test
python -m experiments.knowledge_core_unification.purple_hkb_repro_jan01.repro snapshot test
python -m experiments.knowledge_core_unification.purple_hkb_repro_jan01.repro snapshot bench --output <new-directory>
```

Tests run optimized Python `-O` by design, as data-validation checks must explicitly refuse. The optional snapshot `heap` stage measures cold verified snapshot memory. Data regenerated from deterministic source fixtures; timings/heaps may vary. Existing source-policy and artifact hashes stay intact. No native state or model training outside the experiments.

Deep graph experiments:

```
python -m experiments.knowledge_core_unification.purple_hkb_repro_jan01.repro deep-dp test
python -m experiments.knowledge_core_unification.purple_hkb_repro_jan01.repro deep-snapshot test
```

The `bench` and `deep-snapshot heap` stages use only the explicit source-derived held fixtures and may write regenerated evidence to a chosen new output directory.
