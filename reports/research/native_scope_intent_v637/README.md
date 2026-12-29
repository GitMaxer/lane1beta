# V637 — negative result: binary clause-intent filter can hide ambiguity

Two synthetic intent-prefix tests plus three V636 scope tests pass. Actual BPE/VSA input audit 6311/6313 with A-only positive/negative clause examples, prefix support >=2 independently varied input forms, no answers or reserve inputs in fit. Per seed:

- Same BPE bag positive pairs: prior scope both-correct 12/18, intent_scope 6/18; input correct position 24/36 both (new negated-clause pairs improve from 0 to6/12, while prior positive scope drops).
- Negative position declines: prior 24/36, intent 30/36. Unseen omit and do-not examples improve, but two explicitly positive symbol requests worsen: prior 6/6 decline, intent 0/6 decline. Cue-free identical latent histories 12/12 decline both.
- Fit covers 6/8 positive form families. The binary filter conflates unsupported prefix with evidence of a negative intent, so it may drop a valid candidate and incorrectly turn ambiguity into a single eligible role.

**Do not enable on native generation.** The next candidate must explicitly preserve unknown intent as unresolved, only remove clauses with positive evidence of negative intent, never hide ambiguity by filtering. Add symmetric negative-prefix learning using A-only contrast sets and separate fresh audit; prior V637 panel is dev evidence. No claim of semantic negation.
