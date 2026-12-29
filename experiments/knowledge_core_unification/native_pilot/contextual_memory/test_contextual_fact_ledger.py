from dataclasses import replace
import unittest

from contextual_fact_ledger import (
    CONTEXTS,
    ENTITIES,
    RELATION,
    ContextualFactLedger,
    FactEvidence,
    QueryEvent,
    audit_panel,
    panel,
    teacher_inventory,
)


class ContextualFactLedgerTests(unittest.TestCase):
    def setUp(self):
        self.panel = panel()
        self.ledger = ContextualFactLedger()
        for fact in self.panel.facts:
            self.ledger.ingest(fact)
        self.truth = teacher_inventory(self.panel)
        self.by_id = {query.query_id: query for query in self.panel.queries}

    def test_exact_context_selects_different_value_for_same_entity(self):
        for entity in ENTITIES:
            results = {}
            for context in CONTEXTS:
                query = self.by_id[f"query:{entity}:{context}:w1"]
                results[context] = self.ledger.query(query)
                self.assertEqual(results[context].status, "supported")
                self.assertEqual(results[context].value, self.truth[query.query_id])
                self.assertEqual(len(results[context].witness_ids), 1)
            self.assertNotEqual(results["dawn"].value, results["dusk"].value)

    def test_query_schema_does_not_carry_answer_or_source_id(self):
        query = self.panel.queries[0]
        self.assertFalse(hasattr(query, "value"))
        self.assertFalse(hasattr(query, "answer"))
        self.assertFalse(hasattr(query, "source_id"))
        self.assertFalse(any(value.encode("utf-8") in query.raw for value in self.truth.values()))

    def test_unseen_context_abstains(self):
        query = QueryEvent(
            query_id="query:Liam:noon:w0",
            entity_id="Liam",
            relation_id=RELATION,
            context_id="noon",
            raw=b"Where is the parcel marked Liam in the noon scene?",
            split="heldout",
        )
        result = self.ledger.query(query)
        self.assertEqual((result.status, result.value, result.witness_ids), ("unknown", None, ()))

    def test_conflicting_witnesses_refuse_until_conflict_is_revoked(self):
        query = self.by_id["query:Liam:dawn:w0"]
        conflict_raw = b"A second dawn source places parcel Liam in a yellow crate."
        conflict_value = b"yellow crate"
        start = conflict_raw.index(conflict_value)
        conflict = FactEvidence(
            source_id="fact:Liam:dawn:independent",
            revision=0,
            entity_id="Liam",
            relation_id=RELATION,
            context_id="dawn",
            value="yellow crate",
            raw=conflict_raw,
            value_span=(start, start + len(conflict_value)),
            split="heldout",
        )
        self.ledger.ingest(conflict)
        result = self.ledger.query(query)
        self.assertEqual((result.status, result.value), ("conflict", None))
        self.assertEqual(len(result.witness_ids), 2)
        self.ledger.revoke(conflict.source_id, 0)
        result = self.ledger.query(query)
        self.assertEqual((result.status, result.value), ("supported", self.truth[query.query_id]))
        self.assertEqual(result.witness_ids, ("fact:Liam:dawn",))

    def test_answer_leaked_into_query_is_not_returned(self):
        query = self.by_id["query:Liam:dawn:w0"]
        leaky = replace(query, raw=b"Where is the parcel marked Liam in the dawn scene: blue box?")
        result = self.ledger.query(leaky)
        self.assertEqual((result.status, result.value), ("input_leak", None))

    def test_bad_value_span_is_rejected(self):
        fact = self.panel.facts[0]
        with self.assertRaisesRegex(ValueError, "exact source occurrence"):
            replace(fact, value_span=(0, len(fact.value.encode("utf-8"))))

    def test_duplicate_and_nonsequential_revisions_are_rejected(self):
        fact = self.panel.facts[0]
        with self.assertRaisesRegex(ValueError, "duplicate source revision"):
            self.ledger.ingest(fact)
        revised_raw = b"In the dawn scene, the parcel marked Liam is stored in the violet case."
        value = b"violet case"
        start = revised_raw.index(value)
        revised = replace(
            fact,
            revision=2,
            value="violet case",
            raw=revised_raw,
            value_span=(start, start + len(value)),
        )
        with self.assertRaisesRegex(ValueError, "advance one step"):
            self.ledger.ingest(revised)

    def test_revocation_removes_only_that_sources_support(self):
        fact = self.panel.facts[0]
        query = self.by_id["query:Liam:dawn:w0"]
        self.ledger.revoke(fact.source_id, fact.revision)
        result = self.ledger.query(query)
        self.assertEqual((result.status, result.value, result.witness_ids), ("unknown", None, ()))

    def test_ingest_order_does_not_change_results(self):
        reversed_ledger = ContextualFactLedger()
        for fact in reversed(self.panel.facts):
            reversed_ledger.ingest(fact)
        for query in self.panel.queries:
            self.assertEqual(reversed_ledger.query(query), self.ledger.query(query))

    def test_panel_audit_rejects_answer_leakage(self):
        query = self.panel.queries[0]
        bad_query = replace(query, raw=query.raw + b" blue box")
        changed = replace(self.panel, queries=(bad_query,) + self.panel.queries[1:])
        with self.assertRaisesRegex(ValueError, "contains an answer value"):
            audit_panel(changed)


if __name__ == "__main__":
    unittest.main()
