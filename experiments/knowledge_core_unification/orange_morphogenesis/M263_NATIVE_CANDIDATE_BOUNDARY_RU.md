# M263 — строгая граница экспериментальных native receiver и утверждённого ядра

GitHub Tests на `8f24054` [run 52923025770](https://github.com/GitMaxer/lane1beta/actions/runs/52923025770) и `f0ee309` [run 52923699732](https://github.com/GitMaxer/lane1beta/actions/runs/52923699732) остановились до тестов на `Prepare explicit reviewed CRITICALITY Wave42 source qualification`: `unreviewed CRITICALITY native runtime package/consumer bytes`. Это правильный отказ: even disabled optional files change the approved whole-package hash. Только два добавленных файла, existing source не изменён. Confirmed upstream `6358798` Tests and UKC Smoke green. No changes to CI, existing qualification helper, reviewed record, serializer, import gate or existing runtime modules.

- Source restored to exact 233-file approved package SHA-256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71` (read-only independent canonical digest from the existing documented format). Original M215/M242 classes moved **byte-for-byte** to `native_candidate_payload`, not lost. Candidate package 235 files SHA-256 `f0102d09b7a206eef8a50ba5a56209d72b80e307a56359c4ab142f5e47f3eb1e` is not approved.
- `materialize_native_candidate` explicitly copies only `ziwago`, `experiments`, metadata into a fresh external directory, checks exact approved base and both payload hashes, no `.git`, no Wave42 tools/generated qualification package, no credentials or external data. Marker `ORANGE_NATIVE_CANDIDATE_UNQUALIFIED.json` asserts no production/Wave42 qualification. It refuses already-modified source or destination. Same native candidate class paths and real serializer in isolated copy, no module spoofing or allowlist change. The independent reviewed Wave42 gate would still refuse the 235-file candidate; not attempting to run/claim qualified tests against it.
- Ordinary base Orange component suite explicitly excludes 3 native-only test modules (no silent skip) via `run_reviewed_base_components`; run full research discovery in candidate copy to include them. Separate maintainer review required for any promotion of these two actual native classes. No runtime default changed.

## Reproduction
From clean Orange source root with required dependencies, use a fresh sibling directory (not existing, outside source tree):

```sh
python -m experiments.knowledge_core_unification.orange_morphogenesis.run_reviewed_base_components
python -m experiments.knowledge_core_unification.orange_morphogenesis.materialize_native_candidate --dest ../orange-native-lab
cd ../orange-native-lab
python -m unittest discover -s experiments/knowledge_core_unification/orange_morphogenesis -t .
```

All experiments requiring `ziwago.cortex.source_qualified_afferent` or `phase_source_afferent` must run in that explicit candidate tree. Native data assets separately supplied by researcher, never copied with this command. The source branch qualification remains about reviewed production bytes, not blanket approval of the detached candidates.

Local verification: materializer on approved base 1/1; full isolated research suite 173/173 on exact 235-file candidate (before new grouped-field unit added). The source package remains 233 exactly.

Follow-up on pushed `4b67b6e`: GitHub CI [run52924977759](https://github.com/GitMaxer/lane1beta/actions/runs/52924977759) successfully passed explicit Wave42 source qualification, compilation and test collection; full CPU contract job was still in progress at 07:43 UTC. Python syntax run52924977588 completed successfully. Base component runner 167/167, isolated candidate full suite173/173 at this phase. No extrapolation to full CI green until job finishes.

Verified follow-up at 07:49 UTC: Tests run52924977759 on 4b67b6e completed success; Tests run52925789554 on 13baa7a also completed success. Both Python syntax runs passed.

Latest local reviewed-base component runner after M275: 169/169 tests, three candidate-native modules explicitly excluded as documented.
