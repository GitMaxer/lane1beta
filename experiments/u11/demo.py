"""Four small examples, including a failure of physical attribution."""
from hkb.language import pretty
from .grammar import boot, task
from .paths import trial as observe
from .mixtures import trial as mix
from .challenge import trial as query


def main():
    (base, first, second, whole), _ = boot()
    for d in second.definitions:
        print(d.name[:9], "=", pretty(d.body), "=", pretty(second.expand(d.body)))
    args, _ = task(11200, 2, 0)
    for name, lang in (("base", base), ("whole", whole), ("first", first), ("second", second)):
        law = lang.study(*args)
        print(name, law.status, law.tested, pretty(law.expression) if law.expression else "")
    for name, r in query(11800)["results"].items():
        print(name, r["status"], len(r["question"]), "additional measurements")
    for case in ("object", "pickup", "cancel", "shared_fault"):
        result = observe(11300, case)
        print(case, result["primary"][:12], result["status"], "wrong:", result["wrong"])
    for case in ("three", "second_lag", "identical"):
        print(case, mix(11400, case)["results"]["joint"])


if __name__ == "__main__":
    main()
