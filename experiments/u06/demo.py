"""One case from both directions, five tests, then a separate replication."""
from hkb import CollisionJournal, LawIndex, LawRecord, Investigation, Evidence
from .gas import LAW, PROBES, example


def demo():
    original = example()
    layer, scope, subject, corr = original
    registry = LawIndex([LawRecord.numerical(LAW)])
    print("Laws using T", [entry.key[:10] for entry in registry.using("T")])
    result = layer.evaluate(LAW, scope, subject, corr)
    assert layer.related("start.P", corr) == (result,)
    journal = CollisionJournal()
    print("Collision", journal.record(layer, result)[:10])
    print(f"P = {result.expected:.2f} Pa, measured {result.observed:.2f} Pa")
    print(f"Residual {result.residual:+.2f} Pa, u = {result.uncertainty:.2f} Pa,"
          f" threshold {result.threshold:.2f} Pa")
    investigator = Investigation(result, PROBES)
    for _ in range(5):
        probe = investigator.choose()
        print(f"{investigator.information(probe):.3f} bits | {probe.question}")
        # A known fixture, never a source of new observed facts.
        investigator.observe(Evidence(result.key, probe.name, probe.yes[3] > .5, (probe.name,), "1"))
    print("Candidate explanation", investigator.hypothesis)
    decision = investigator.validate(original, (example("a", factor=1.06), example("b", factor=.95)),
                                     factor="Z")
    print("Revision", decision.state, decision.revision.version)
    print("Original reading", journal.for_fact(layer.version, "start.P")[0].observed)
    assert len(journal.for_law(LAW)) == 1 and LAW.key in layer.laws
    assert decision.revision.key not in layer.laws


if __name__ == "__main__":
    demo()
