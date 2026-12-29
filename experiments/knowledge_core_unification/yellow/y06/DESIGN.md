# Y06 — protect previous different-partner ONSET margin at same anchor

Research only. Fixed Y04 task and Y03 factorized transport. Motivation from
first Y05 seed2971 STOP protection: 4/8 held exact native answers with EOS
instead of 0/8, but within each source key both contexts still select the
same content token, all complete acquired pair gates fail. Target-vs-EOS
margin improved while context-specific content discrimination remains.
Preserve the exact Y05 STOP guard in both new candidate and control.

For an actual supervised ONSET update with source key `phase-anchor-partner`
and target t, select only previously scored ONSET feature rows from the
same stable anchor group with a distinct supervised target. This bounded
causal bank (max 12 entries, one last read per actual train source) contains
no held examples, future features or output arbitration. Protect their
prior target-minus-current-target margin by projecting the current actual
rank-one read x into their orthogonal complement. For STOP keep the original
Y05 full ONSET bank target-minus-EOS protection. Native CE error, optimizer,
learning gain, representation/Mesh credit and exact source runtime stay
unchanged. No inference-time override. Pair-mass-sham uses same rank and
current-owner projected norm at ONSET with fixed random unrelated subspace;
STOP law identical across both. Actual W rounding tested against observed
prior/after margins and independent projection. No amplitude amplification.
Only same-anchor competing targets are protected at ONSET; not all other
content or every past state.

Same native acquisition schedule and gate from Y04: 48 actual A lessons,
8 held wrappers with two partner contexts per anchor; native full vocabulary
and learned EOS; independently declared anchor role distinct from asked
partner answer. B only after at least one genuinely newly acquired held pair
as defined in Y04. Seed2971 pair_guard then pair_mass_sham; repeat both on
2999 only if the autonomous cycle deadline permits; all started runs retained.
No tuning using held outcomes; no main/shared/native activation.

Fixed source pins before Y06 execution: pair_guard.py
`2cc66f748aaa77fcfc0b2410ca572a29286aa78cc7c06a46b4939b956179a1ab`, probe.py
`f04ff15376f8a447eff6cdf404ea5b4c2ce42c2149b0c4e6f20c0fcdef58d30d`;
parent exact Y05 projector guard and Y04 task pinned in code.
