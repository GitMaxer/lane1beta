# Recurrent benchmark pin issuer cap erratum (2027-01-02)

Audit scope: GY19 cold recurrence, GY19 Q-only recurrence, final Q+E
recurrence, explicit deadline outputs. This is offline benchmark
accounting/issuer behavior, not a production GOA authority path.

* Cold recurrence source 88c1747fbffc91390c7322b4e352b5bbfa057feea1d344663c30a27b430ef675:
  actual immutable fixture recorded combined caller pin + catalog issue
  work. Runtime checks common>grant before calling args_for, consumes at
  most grant on conservative underfunded branch, performs no caller pin
  or catalog issue. S graph issuance is preceded by metered extraction,
  independent view audit and graph construction; remaining cap passed
  to internal same-current graph session. Q delegates to bounded public
  clarification. No tiny pin bug.
* Q-only recurrence source 28d9f4ef3fbfa6ab98745f14ef399657710d42525fc31c83685bdb3b1dbe5061:
  inherits identical prechecked fresh E path; Q shared menu reserves
  final pin fee before any stage work. No tiny pin bug.
* Final Q+E recurrence original source 5e3f1a42c7bda1c9c776c2d1c40c789cf6b8fa79850879cb4ceb610992758231:
  moved caller pin into new episode-local E initial issuance, but called
  unbounded helper before comparing actual pin fee to grant. Although
  reported work capped, actual helper could do 70 units with less than
  70 remaining. Instrumented all frozen new policies: underfunded first
  E attempts FIT14, CAL14, GATE14, HELD24 (66 total). Corrected only
  that line/path to pass explicit bounded CatalogBudget and conservatively
  charge grant on failed bounded attempt. No policy, fixture, seed,
  utility, grant, selection, acceptance or gate change. Added actual
  tiny-pin test. Corrected source
  97d9ee56c3b9c62ed4959f852ef6117ed754f5ac8041a47314d40edd40b610e3.
  Reran frozen protocol; recurrent_both_metrics_strict.json compared
  recursively to untouched original recurrent_both_metrics.json:
  only source_sha256 differs, all actual reported metrics, per-cap
  counts, subgroup vetoes and negative conclusion identical. Old raw
  retained, new strict raw canonical. No earlier snapshot overwrite.
* Explicit deadline outputs source
  8b36adcafcb2eb3801aa04020c022eb336ab96e997b352c29bab5ca7559c7106:
  audit found current implementation already invokes bounded pin helper
  with cap <= grant, conservatively charges failed cap. Actual S stage
  replay explicitly checks newly audited result, no old valid bit.
  Tiny pin tests confirm cap argument is 1 for 1-unit stage. Original
  snapshot untouched; strict-dependency rerun separate file.

Three independent audit tests in test_recurrent_pin_audit.py verify
underfunded predecessor arms never call args_for, new Q+E and deadline
arms actually pass tiny cap to real issuer. Together with both and
deadline unit tests, 12/12 passed on pinned actual HKB. No hidden actual
work beyond authorized tiny issuer grants now in newer benchmark; old
results remain conservative negatives and corrected metrics exact.

Final explicit deadline protocol rerun against corrected dependency:
deadline_outputs_metrics_strict_dependency.json byte-identical to original
deadline_outputs_metrics.json.

Package integration note: relative imports only below to use one installed GOA module namespace; no change to benchmark decisions/fees/protocols. Raw strict benchmark snapshots retain exact original executable source SHA. Re-run as python -m package.module.

- benchmark_recurrent_both.py: scratch 97d9ee56c3b9c62ed4959f852ef6117ed754f5ac8041a47314d40edd40b610e3, package be37275ded0ce5fc34ed7476ad394de3eca5108178c9d1e87fc7df26e3cbb513
- benchmark_deadline_outputs.py: scratch 8b36adcafcb2eb3801aa04020c022eb336ab96e997b352c29bab5ca7559c7106, package cb4148dda07c037bd96eddc1ff06b6ab51512b5b4408d2574165acd3d50d105c
- test_recurrent_both.py: scratch ff729d44a185a622ac9e763e35baa6fcd1778c7f77e691708b9964b2b81399ae, package 4dc62c9e829b4af18bf256b33174ce1d32efc1e6e2d11ac40214e82fbd5e1be3
- test_recurrent_pin_audit.py: scratch edb11810c68be1b4fdd9f70d375983a961a8e3c3b1b9d3742b2bc565f851ed09, package 30a72d9eb89e4d81afe85d079cf7c7bbedc231ef60984da7f463ceed261e327b
- test_deadline_outputs.py: scratch c3c3462891e46192d6ab2123670977caa8f029d95a96a2919e848006448c0850, package 76c2daa0f762440ad327dd40e9b66aba55b7ddd147ce6bbc1f96b40fc8739543

Exact package-level replay of both locked panels after relative-import adaptation: strict recurrent and deadline result objects identical to scratch strict output except the benchmark source_sha256 field (now actual package source). Both package metrics files retained separately; historical raw snapshots unchanged. No outcome/cap adaptation.
