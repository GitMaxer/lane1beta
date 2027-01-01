"""One condition. Three independent local decisions. Read-only evidence."""
from hkb import Extension
from .growth import treebanks


def main():
    study = treebanks()
    reader = Extension(study.world, study.train, study.core)
    axis = reader.axis
    if axis is None:
        print(reader.reason)
        return
    print("Кандидат", " + ".join(v for _, v in axis.term), "→", reader.view.classes[axis.label])
    print("Испанский корпус. Сохранено расхождений", len(reader.exceptions.entries))
    print("Исправлено", axis.balance.fixed, "испорчено", axis.balance.spoiled)
    for name, (local, test) in study.destinations.items():
        gate = reader.validate(study.world, study.witness, local)
        print(name, "допуск" if gate.passed else "отложено",
              f"{gate.local.fixed}/{gate.local.changed}")
        baseline = reader.ablation(test, gate, "base")
        blind = reader.ablation(test, gate, "extended")
        first = next(i for i, (a, b) in enumerate(zip(baseline, blind)) if a != b)
        detail = reader.explain(test, gate, first)
        print(" ", detail["subject"], "база", detail["base"], "гипотеза",
              detail["candidate"], "решение", detail["decision"])
        print(" ", "наблюдений целевой связи в карте",
              len(study.world.lookup(name, detail["subject"], detail["relation"])))
        y = study.truth[name]
        print(" ", "верно до проверки / при прямом переносе / после допуска",
              int((baseline == y).sum()), int((blind == y).sum()),
              int((reader.predict(test, gate) == y).sum()), "из", len(y))


if __name__ == "__main__":
    main()
