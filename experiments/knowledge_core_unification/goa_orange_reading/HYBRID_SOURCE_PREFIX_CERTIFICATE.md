# R28 coarse compact source prefix + exact joint refinement

R27 strict combined numerical source-cell/model gap proof is unchanged.
The difference is scheduling/transport only. The actual producer first
encodes a coarse depth1/2/3 triangle packet for each explicit candidate
(observed facets only, full simplex for missing). Receiver independently
decodes each compact packet, so current depths/codes reflect actual
revealed source information before any adaptive choice. Initial source
bits count toward the identical declared cap. R27 joint model/source
or fixed16 adaptive source policy then chooses a full round solely from
current initial prefixes and actual decoded model radius/bounds. No
hidden child or full source value accessed before round chosen.
Strict numeric winner still requires actual combined lower gap >0
against every available competitor; unknown whole candidate prevents
strict winner and hybrid sends no unnecessary bulk in that case.

Replay initial packets plus G114 compact refinement rounds from their
actual depths (not from zero); validate exact nested prefixes and
requested order, reject malformed/truncated/duplicate/wider-scope
records. Model commands replay next-tier chunks from initial8 or16;
actual bitplane bytes read/decoded. Final actual source/role identity
remains independent, no factual/source/native authorization from
numeric cells. Missing facets remain depth0 and never refined.

Transport accounting distinguishes actual initial compact packet bytes,
incremental 2B header +2B per source refinement word, model commands,
unique model read plane data, resident complete packed model, repeated
model decode bytes. Final cell archive measured separately; it is not
duplicated in actual transport if receiver already has the initial
packet and incremental commands. For one-shot bulk or no incremental
cell changes, the initial packet is already the final archive. Report
optional final archive duplication separately only if changed or
initial packet absent. Initial actual producer encoding and receiver
decoding, incremental encode/decode, model command/decode, bounds
and online/total CPU measured explicitly. Direct full FP64 source
score and strong fixed16 bulk/step and fixed8/joint-step controls.
These are numeric local/source producer protocol measurements,
not network/HKB physical I/O or native cognition.

Policy selection prelocked on independent CAL full-observed actor
queries only: maximize strict certified count, then minimize mean
actual transport, median CPU, lexical policy. Save CAL raw results
and exact model coefficient digests, lock selected cap4 and cap8
policies before any HELD target load. HELD runs only selected hybrid,
strong controls, full/missing variants; no retuning. Existing G113
held reused, not fresh learning evidence. No automatic default.
