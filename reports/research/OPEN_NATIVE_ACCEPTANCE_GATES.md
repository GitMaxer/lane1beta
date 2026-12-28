# Открытые native acceptance gates после исследовательского цикла

Это список известных отказов измеренной выборки тестов, не исчерпывающий
перечень проблем всей системы. Не следует автоматически менять assertions,
снимать ограничения или включать экспериментальный runtime для устранения
этих отказов. Все 15 failing test IDs в окончательной парной выборке уже
существовали на исходной ветке. Тестовые исправления текущего цикла устранили
14 других исходных отказов на той же выборке, не изменяя native core.

Источник: [V574, текущая исследовательская ветка](fixture_consumers_final_branch_v574/README.md)
1272 passed / 15 failed / 2 skipped; [V575, исходный SHA](fixture_consumers_final_initial_v575/README.md)
1258 passed / 29 failed / 2 skipped. Одинаковые 93 test-файла, public BPE
assets с pinned SHA и пустой local runs-каталог для временных артефактов.

| Gate | Actual observed failure | Next action |
|---|---|---|
| four RefractoryAwareAdaptiveDwell historical SPEECH-004 tests | missing original reports/speech/SPEECH-004/run_experiment.py | Obtain authorized original runner and verified source inputs; no reconstructed historical S003. Public independent negative observations V558–561 are not a substitute. |
| test_stored_episode_with_nonpositional_id_votes_in_real_decoder | invalid_recall_receipt rather than supported_previous_tick | Audit actual resident owner, source receipt, episode identity and tick lineage; never relax the receipt check solely to recover old output. |
| test_matched_probe_replays_state_and_holds_l5_shortlist_fixed | old probe expects missing SpikingLanguageLoop.n_l5 | Establish current native feature partition contract; port diagnostic only when source-equivalence validated. |
| test_episode_conflict_is_bounded_and_zero_for_identical_evidence | old _language_js_divergence API absent | Compare supported current conflict mechanism and original intended numerical invariant; no fabricated API reuse. |
| test_organism_channel_is_off_by_default | old expected default flag false, observed true | Determine chosen runtime policy with maintainer; do not silently flip default in R&D branch. |
| test_explicit_config_does_not_replace_restored_integrated_state | restored IntegrationConfig identity comparison fails | Audit expected value/identity contract and exact state lifecycle; no default modification. |
| test_generation_v20 | no learned mesh vocabulary | Build a valid actual trained fixture with explicit native vocabulary provenance; no inference token injection. |
| test_real_token_window_matches_all_physical_subticks | actual aggregate 0 versus expected 0.707106… | Investigate exact stamped native event receipt and readout aggregation on matched physical ticks; no mask to force equality. |
| test_language_snapshot_replays_window_and_restores_prediction_telemetry | pending SLL prediction credit must be consumed before restore | Treat guard as explicit lifecycle boundary; verify valid consumed transaction then snapshot, retain refusal for outstanding credit. |
| test_training_report_distinguishes_observed_partial_and_complete_pair_paths | observed vs expected fully_trained | Compare actual source/teacher evidence and physical clocks; never upgrade observation label without verified training. |
| test_relay_reports_connected_phrase_boundary_and_unwired_spindle | expected connected relay trace not observed | Check actual event topology and receipt across awake/sleep transition with independent source. |
| test_auto_dwell_route_lock_is_removed_before_transition_tick_cortex_forward | stale or inconsistent live chemical bundle | Audit actual chemical bundle ownership/tick phase and temporary route lock from current native lifecycle; no stale bundle bypass. |

Separate compatibility gate: [V540](main_source_revision_anchor_v540/README.md):
current exact main lacks capture_vote_ancestry in the older native vote API.
[V578](main_vote_ancestry_admission_v578/README.md) now refuses this before
training/observer installation, preserving exact owner state. Branch explicit
API is present ([V577](vote_ancestry_admission_v577/README.md)), but this
admission check alone is not proof of correct raw behavior.

All user-visible results preserve scope: selected CPU fixtures and actual
public event streams, no whole-organism/G3/private checkpoint or hardware
qualification; no main merge.
