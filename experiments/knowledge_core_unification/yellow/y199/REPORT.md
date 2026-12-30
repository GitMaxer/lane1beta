# Y199 positive evaluation-frame observer and future native score reuse
Important integration obstacle: `require_evaluation_access(owner)` in
`ziwago/organism/evaluation_ownership.py` is a negative guard: when there
is no active evaluation it returns normally. A numerical correction
must not infer positive authority from this result or from the numeric
`_evaluation_depth` alone.

The experimental `EvaluationFrame` observer binds the exact native
tracked ready top process/owner frame (weakref, no owner retention),
actual execution/thread/task, and requires the same owner loop,
no pending native prediction credit and explicit native
`without_prediction_credit` context. Inner native frames suspend outer
observation, revocation follows native context expiration, and a copied
context cannot authorize foreign or later evaluation. Uses native private
state for research; not a public release API or arbitrary writer sandbox.

Test result: 5 new pure synthetic-owner fixtures exercising the actual
native evaluation reservation and credit-suppression context, plus all5
existing pure native RNG-ownership tests PASS. Includes unreserved/forged
depth, pending credit, nested same and distinct owner frames, stale copy,
foreign thread/task and pre-snapshot/restore boundary. No native
organism/real RNG/rollback, semantic or production hook claim.

## Future smallest reviewable integration
In `ziwago/cortex/spiking_language.py:SpikingLanguageLoop.predict`,
the complete-ordered-vocabulary path computes
`scores = (read.to(self.w_projector) @ self.w_projector).to(features)`
after original cortical_features, last_features and telemetry. This is
the only proposed reuse boundary, **not decoder_input** (also used by
teacher/transposed-credit and auxiliary paths). Keep native full-order
credit logic, telemetry, last_features, sparse/reordered vocabulary
and normal learning unchanged. Add explicit option only after review,
requires positive native evaluation frame and without_prediction_credit,
actual source FactPermit, current row/leaf/source and same multidimensional
key, actual first ONSET, eventful finite 516D CPU FP32 read, full ordered
vocab, exclusive native owner and exact W/epoch/current binding checks.
If any identity/scope/proof fails, original read path. No inference-time
training target, no post-mesh score fusion, direct token/EOS actuation
or source-authority grant from compressed memory.

The native positive-query API should be proposed next to existing
ownership service; don't expose/manipulate private state in production.
The owner-level query scope must separately recheck actual FactPermit
before and after numerical score lease; unauthorized and unregistered
read must be identical to original. A full closed native evaluation
transaction and original owner restoration check are required before
publishing generated answers from the candidate. Keep exact source
and numeric certificate distinct. Need actual composed two-seed
full-vocabulary parity and native timing in next authorized cycle,
together with training credit/owner lifecycle, corruption, stale/unknown,
foreign task and reentrant restoration controls. This does not install
the integration. No default/main/shared.
