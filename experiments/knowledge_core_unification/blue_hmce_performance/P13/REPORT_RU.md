# P13 — adversarial strict companion для замороженного P9

Ни одного изменения оригинального P9 (код/манифест/receipt index/исторический scorecard). Exact latest shared md-ee90b014e7483575809a9a0e7e0eca1262861e46 (local origin ref) донор qualification_strict.py и test_qualification_strict.py сохранены byte-exact. Donor original P9 qualification.py SHA bb088448137cafa28e01956e99d0e8e2ecc8af3918977a5843de0489a4baeb5b, test_qualification.py SHA d76cbd3fa6e0722495a3637b037fc4bc8ea1d76ead9682d1ac81026066a2a132; exact shared companion SHA08d206b57bca0d48dbf25b17db12d86a05c4da7137a5a9cf8280f95ac6edeace и tests SHA0f670bca981cbcb742ecd704d28f4d072f602d7d8a706a4dfc6d10821ac6597e.

Independently reproduced two real evaluator failure modes on synthetic fixtures: (1) previously correct source remains key but expected target becomes null, original P9 gave RESEARCH_GATE_PASS; (2) comparator incomplete/unrestored/actual score join missing, original also gave PASS. Exact shared companion rejects both and adds hard typed join, same source cohort/target continuity, direct evidence, complete/restored stock+sham checks. 23/23 tests passed.

Additional independent adversarial failures in exact shared companion (synthetic only, not native evidence):
- nonnumeric auxiliary actual norm string "claimed" in every arm: shared gate PASS;
- boolean False masquerading as numeric conflict count0: shared gate PASS;
- integer1 masquerading as exact=true: shared gate PASS;
- arbitrary placeholder dataset digest of same length rather than verified exact post-source cohort SHA: fixture PASS.
Versioned qualification_strict_v2.py invokes exact shared and only adds hard typed evidence checks. It never upgrades any original or shared refusal. Numeric auxiliary values finite/nonnegative, except explicit actual per_write_matched Boolean true; position/scored counts exact int domain, no bool numerics. Source conflict count int≥0 (unknown missing). Typed reported_exact/native surface/events/EOS/clock and direct ref/family witnesses; actual exact normalized post source cohort digest recomputed; all candidate/control phases validated separately. Strict v2 blocks all six counterexamples; valid all-pass typed synthetic fixture remains research-only PASS, release_permitted false. 31/31 total tests.

Actual frozen P9 receipt_index SHA verified from historical manifest and separately re-scored through shared strict and v2; all eight historical comparisons remain NOT_QUALIFIED. No new native runs, training, or data manipulation. Two new scorecard JSONs preserve stronger missing/failure predicates, not rewrite historical report.

**Future rule:** never promote from original P9 alone. Use strict_v2 through verified raw adapter, no fabricated normalized evidence or caller-assigned adapter approval. Still a conservative research gate, always release_permitted=false. New raw adapters for G12/G14 must prove exact actual provenance/state/score/physical/dependency context before invoking it; this detached checker cannot authenticate arbitrary Python claims.

Reproduction:
    PYTHONPATH=../P9 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_qualification test_qualification_strict test_strict_v2
    sha256sum -c SHA256SUMS

Shared STRICT_README/STRICT_SHA256SUMS retained unchanged; original shared manifest paths refer to donor layout beside P9. This separate package SHA256SUMS is locally verifiable.
