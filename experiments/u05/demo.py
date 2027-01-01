"""One blind request, one candidate, and one independently measured frontier."""
import json
from hkb.exchange import Teacher, Exchange, prompt
from hkb.frontier import Source, Frontier, Search
from hkb.partition import PartitionBook
from .worlds import control


def demo():
    s, dev, pools, labels = control()
    book = PartitionBook(s.world, s.train, s.core)
    f = Frontier(*(Source(book, s.world, dev[k], pools[k]) for k in ("B", "C")))
    search = Search(f, "directed", 8, 5100)
    t = Teacher("simulator", "1", "local fixture", ("fixture",))
    question = prompt(search)
    batch = Exchange([question], [t])
    packet = json.loads(batch.export(t))
    print("JSON", json.dumps(packet, ensure_ascii=False))
    packet["answers"][question.key] = "yes"
    batch.collect(t, json.dumps(packet))
    print("Teacher", batch.status(question.key), "measurements", len(search.history))
    while (q := search.ask()) is not None:
        domain = f.sources[q.side].origin.scope
        search.observe(q, labels[domain][q.row])
    rev = search.revision()
    print("Support", [g.observed.changed for g in f.gaps(1)], "->",
          [g.observed.changed for g in f.gaps(1, rev)])
    panel = s.destinations["C"][1]
    for a, b in ((f.initial, rev), (rev, f.initial)):
        diff = f.compare(s.world, panel, a, b)
        print(a.active, "->", b.active, diff["events"], len(diff["changed"]), "changed",
              diff["changed"][0])


if __name__ == "__main__":
    demo()
