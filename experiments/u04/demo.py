"""Show one inference, a reversible branch change, and a simulated research question."""
from hkb import PartitionBook, Research, Candidates
from .worlds import synthetic, hide_local
from .questions import committee


def main():
    s = synthetic(4013)
    book = PartitionBook(s.world, s.train, s.core)
    dev, test = s.destinations["C"]
    edition = book.validate(s.world, s.witness, dev)
    for check in edition.decision:
        node = book.rules[check.rule]
        print(check.rule, " + ".join(v for _, v in node.term), "→", book.view.classes[node.label],
              "на своей области", f"{check.local.fixed}/{check.local.changed}")
    i = next(i for i, r in enumerate(test.records) if r[2:5] == ("a=1", "b=1", "c=1"))
    trace = book.explain(s.world, test, edition, i)
    print("Сработали", trace["matched"], "решение", trace["decisive"], trace["value"])
    alternative = book.suspend(edition, 2, "аудит третьего условия")
    print("После отзыва", alternative.active, "у среднего правила осталось",
          f"{alternative.decision[1].local.fixed}/{alternative.decision[1].local.changed}")
    print("Исходная редакция", edition.active)
    hidden = hide_local(s)
    blind = hidden.destinations["C"][0]
    votes = committee(hidden)(blind)
    session = Research(Candidates(hidden.world, blind, votes), 4, 4100)
    while (q := session.ask()) is not None:
        label = q.query.candidates[dev.labels[q.index]]
        session.observe(hidden.world, q, label)
        print(q.query.subject, "ожидаемое снижение риска", round(q.gain, 5),
              "ответ", label, "выбрана версия", session.winner)


if __name__ == "__main__":
    main()
