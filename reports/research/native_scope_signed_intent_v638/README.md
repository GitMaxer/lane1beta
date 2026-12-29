# V638 — tri-state intent: unknown is not negative evidence

**Completed input-only BPE/VSA audit, not native speech qualification.** V637 binary filter wrongly transformed some two-query inputs into single role because an unsupported prefix was dropped. V638 separately fits positive and negative clause-onset prefixes from A-only supervised input contrasts; each learned prefix has at least two independently contrasted positive form families and no opposite training prefix. Classification = positive / negative / unknown; if both sides match, unknown. Only explicit negative evidence excludes a relation-localized scope. Unknown viable scope stays unresolved and prevents choosing another candidate; multiple positive or ambiguous scopes decline. No labels/target symbols or reserve answers in fit. No forced refusal/output routing.

Training inventory expanded via A-only positive openings and counterbalanced explicit negative act forms; two fresh actual BPE/VSA seeds6315/6317 and fresh fillers55–60, new reserve pairs and adversarial negatives. Per seed:
| Input audit | Prior scope | Binary intent on same expanded fit | Signed intent |
|---|---:|---:|---:|
| Same-token-bag pairs both roles correct /18 | 6 | 18 | 18 |
| Correct positive positions /36 | 12 | 36 | 36 |
| Negative correct declines /36 | 30 | 30 | 36 |
| Cue-free identical counterbalanced histories decline /12 | 12 | 12 | 12 |

Binary procedure's false relocation is different here: it accepts the valid command while hiding unknown alternative act "state", 6/6 test negatives; tri-state retains unknown and declines. Positive and negative prefix matching are still restricted lexical observed cues, not automatic logical negation or semantic understanding. Fresh clauses use familiar command-prefix families and novel combinations. The result supports a causal native fixed-W crossover on heldout multi-clause queries with same BPE bags, explicit wrong-answer/decline metrics and negative controls; it does not justify production activation. Raw per-row receipts in JSON. 4 targeted mathematical/local tests (including two new tri-state checks) passed.
