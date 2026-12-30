# Candidate next phase after Y25: Q8 physiological replay provenance

Evidence from current source:
- Flat training (ziwago/organism/flat.py:4498ff) stores native language_episode
  with memory_query, target IDs and key from actual stimulus IDs (-1 separator)
  plus native learning receipt, through life.record_credit.
- OctWriter encapsulates exact current stable + leaf occurrence and row,
  but the native composed ZiwagoOrganism._swr_language_replay_writer
  (organism_core.py:978ff) resolves by payload.query resonance and may register
  unscoped traces. Do not equate that to source-qualified Q8 replay.
- The previous Q8 native probes instantiate bare Flat; the composed owner
  installs external_sleep_phase_fn in ZiwagoOrganism.__init__. Therefore
  actual NREM→SWR gates need the composed owner, same object used for each
  matched arm. Do not force ACh/adenosine or manually emit SWR.
- `hippo._prepare_swr_replay` validates probabilities, mixes freshness and
  abs(error)+beta_unc*uncertainty; native trajectory includes contiguous
  neighbors, so priority of a seed is not proof every replay event is eligible.
  `transition_policy=provenance_only` available, but don't silently change
  default in other arms. A per-instance source-bound callback must reject
  stale/ambiguous targets before any apical write. Native physical state may
  change under sleep; source sidecar and raw Q8 row authority must remain valid.
- First preflight: construct fresh composed owner using actual BPE assets,
  Q8 2 contexts × 9 cues; acquire via the same native writer. Inspect actual
  stored episode payload key, query geometry, learning_receipt, target/prefix;
  independently join exact prompt BPE → trained source SID → current original
  and derived leaf → unique real CA3 row → stored acquired trace.
  Verify whether payload.query is already Q8 actual row/query or raw anchor.
  Reject any mismatch; no rewriting payload from held answers. If native
  stored query differs, only an explicitly versioned scoped replay adapter
  backed by actual write receipt is a candidate; don't force native resolver.
- Measure natural physical NREM/SWR opportunities with awake initial chemistry,
  fixed tick budget, actual gates and endogenous transitions. If no naturally
  qualified native replay events, record negative separately before requested
  sleep boundary test (never call requested 'naturally initiated').
- Compare stock/native physiology-only vs source-qualified random vs risk-based
  replay at matched actual tick and callback budgets, after Y25. Risk from
  acquired training events/current native features, not held target:
  margin drop relative to prior observed ONSET, event silence or actual loss,
  plus prior replay recency. Candidate priority
  p_i ∝ (epsilon+native risk_i) × source_current_i × age balance.
  Compare fixed matched dose and random selection; cap per cue/context to
  avoid repeatedly replaying same pole. No training on generated answers.
  Full held output+EOS, old retention/new uptake, row/trace authority, actual
  replay counts and state differences are separate metrics.

## Primary literature (checked 2026-12-30)
- Schapiro et al. (2018), awake rest hippocampal replay prioritizes weaker
  memories: https://www.nature.com/articles/s41467-018-06213-1
  Human fMRI correlational evidence, not proof of causal SNN sleep schedule.
- Kim et al. (2022), sleep-like unsupervised replay alleviates forgetting:
  https://www.nature.com/articles/s41467-022-34938-7
  Local Hebbian noisy activity in ANN, not Q8 or native physiological gate.
- Sleep prevents catastrophic forgetting in spiking neural networks by forming
  a joint synaptic weight representation (2022):
  https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1010628
  SNN RL task, offline unsupervised STDP with simulated sleep, not source proof.
- Aljundi et al. (NeurIPS 2019), Maximally Interfered Retrieval:
  https://proceedings.neurips.cc/paper_files/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html
  Rank replay by predicted loss increase; adapt using existing local observed
  event credit, do not introduce a global gradient optimizer.
- Electrophysiological mechanisms of human memory consolidation (2018):
  https://www.nature.com/articles/s41467-018-06553-y
  Ripple-associated encoding-stage-specific patterns, replay content matters.
- The role of experience in prioritizing hippocampal replay (2023):
  https://www.nature.com/articles/s41467-023-43939-z
  Experience variability and accumulated awake replay influence sleep replay;
  simple priority is a hypothesis, age/frequency controls needed.
