# V66 — authenticated native rank retraction and exact revision

02:42–02:50 UTC (implementation/tests then actual public BPE
panel 02:48–02:50). Extends V62; contrast insertion-only
[streaming ridge sketch](https://proceedings.mlr.press/v130/shi21b.html).
Retraction requires original exact TrainingCapture digest
(all fields) and active membership; no old feature/target rows
persisted in compact state. Project authenticated original x
into current span, subtract Gram/cross/count receipts, reject
invalid support. Clone transaction before commit, full state
digest includes used identities and prefill hashes. Eigen-compress
unsupported directions only within explicit tolerance;
reject negative unsupported Gram or cross residual rather
than repairing arbitrary state. No fixed-size approximation
or general full-rank guarantee. Two focused tests.

Fresh actual full native Flat owner seed1511, public BPE
material sequence task from V62 recipe, independently acquired
12 training captures (36 actual eventful rows,168 physical
acquisition ticks). Initial six old captures fit, then
authenticate and retract four actual old captures, append six
new captures, remaining two old+six new. Altered original
receipt rejected and full state hash unchanged. Ordinary
native clean rebuild and existing compact support
authenticated retraction reference both evaluated.
Old native weight bit-exact (max diff0);
revised candidate also bit-exact clean rebuild and compact
support reference max diff0. Rank36→24 after removal,
discarded absolute eigen sum1.62e−14, cross norm1.77e−13,
Q orthogonality error2.0e−15. Persistent statistics104680B
vs dense3317080B and compact support2150768B:
31.7× /20.5× smaller. Output projector and transient
eigendecomposition/clone overhead excluded. 16 actual
native independent free runs (212 physical ticks),8/8
pairwise identical raw rows, exact completions0.
Correct math/storage; no semantic forgetting/knowledge
quality claim, no default activation. Next exact detached
main receiver test with independent native acquisition.
