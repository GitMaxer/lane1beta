"""Supply explicit factual observations outside the scoring and routing functions."""
from proposal import FactObservation, FactSlotRegistry, LiteralOccurrence, Registry, rp

# Separate from the teacher. The statements are fixtures, not independent human testimony.
EDGES = (
    ("North", "Alice", "John"), ("North", "Paul", "Alice"),
    ("South", "Alice", "Mary"), ("South", "Mark", "Alice"),
    ("North", "David", "Mark"), ("North", "Mary", "David"),
    ("South", "David", "Paul"), ("South", "John", "David"),
    ("West", "Alice", "John"), ("West", "Alice", "Mark"),
)


def span(registry, raw, sid, word, role, lo=0, hi=None):
    piece = word.encode()
    hi = len(raw) if hi is None else hi
    if raw[lo:hi].count(piece) != 1:
        raise ValueError("unqualified occurrence")
    i = raw.index(piece, lo, hi)
    x = LiteralOccurrence(rp.SCOPE, sid, 0, f"{sid}.{role}.{i}", raw, i, i+len(piece),
                          role, "place" if role == "context" else "person", word)
    registry.add(x)
    return x


def observations(*, revoke=False, early=False):
    registry = Registry()
    bank = FactSlotRegistry(registry)
    for i, (place, giver, receiver) in enumerate(EDGES):
        if early and i in (1, 3, 5, 7):
            continue
        for group, text in enumerate((f"{giver} gave a note to {receiver} in {place}.",
                                      f"In {place} a note reached {receiver} from {giver}.")):
            raw, sid = text.encode(), f"witness.{i}.{group}"
            receipts = [span(registry, raw, sid, s, r) for s, r in (
                (giver, "giver"), (receiver, "receiver"), (place, "context"))]
            bank.observe(FactObservation(sid, str(group), *receipts))
            if revoke and i in (1, 3, 5, 7):
                registry.revoke(receipts[2].occurrence_id)
    return bank
