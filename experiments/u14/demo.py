"""A rejected peak, a learned link, a second response, and its observational twin."""
from .operators import learn, prepare
from .policies import prepare as challenge
from .regimes import prepare as observe


def main():
    _, arms = challenge(14001, "gaussian")
    screen = arms["sequential_local"]
    print("Probe indices", screen.index)
    print("Errors", [round(y-p, 6) for p, y in zip(screen.predicted, screen.measured)])
    print("Full and nested", arms["sequential"].status, screen.status)
    book, _ = learn()
    print("Operation and number of independent witnesses")
    for d in book.definitions:
        print(d.operation, len(d.witnesses))
    w, decisions = prepare(14200, "ring", book)
    test = w.block(4)
    for name, run in decisions.items():
        report = run.decision.transfer(test)
        print(name, run.status, len(report.credited), "of", len(run.decision.family.archive.events))
    for kind in ("gaussian", "inverted", "second", "artifact"):
        _, result = observe(14300, kind)
        print(kind, result.status, result.alternatives, result.key[:12])


if __name__ == "__main__":
    main()
