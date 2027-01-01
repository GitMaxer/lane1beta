"""Cross-source and cross-domain comparisons on true, shifted and noisy contexts."""
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from hkb.core import Fact, Role, Map, digest
from hkb.semantic import SemanticModel, Query, View
from hkb.bridges import Extension, balance
from .prepare import FILES, BASE, EXTRA

UD = Path(__file__).resolve().parents[2] / "data" / "ud03.csv"
SEEDS = (3119, 3163, 3221)
CASES = ("compatible", "noise", "shift", "bad_source", "permuted")


@dataclass(frozen=True)
class Study:
    world: Map
    train: object
    witness: object
    destinations: dict
    truth: dict
    core: int


def build(roles, core, classes, blocks, source, witness, targets, relation):
    entities = dict.fromkeys(classes, relation)
    schema = tuple(Role(r, "case", r) for r in (*roles, relation))
    facts, questions, truth = [], {}, {}
    view = View(relation, tuple((r,) for r in roles), classes=classes)
    for (domain, stage), rows in blocks.items():
        qs, outcomes = [], []
        for i, (values, outcome) in enumerate(rows):
            name = f"{domain}.{stage}.{i}"
            entities[name] = "case"
            qs.append(Query(domain, name, classes))
            outcomes.append(outcome)
            for role, value in zip(roles, values, strict=True):
                if value is not None:
                    obj = f"{role}={value}"
                    entities[obj] = role
                    facts.append(Fact(name+"."+role, domain, name, role, obj, domain))
            if stage == "dev":
                facts.append(Fact(name+".out", domain, name, relation, classes[outcome], domain))
        questions[domain, stage] = qs
        if stage == "test":
            truth[domain] = np.asarray(outcomes)
    world = Map(entities, schema, tuple(facts))

    def panel(key, stage="dev"):
        return view.extract(world, questions[key, stage], training=stage == "dev")

    return Study(world, panel(source), panel(witness),
                 {k: (panel(k), panel(k, "test")) for k in targets}, truth, core)


def treebanks():
    if sha256(UD.read_bytes()).hexdigest() != "1042cd84daf8e93064d56ca75b438595f69ebc3ad6eed024ae8914409c963c26":
        raise ValueError("unexpected UD counts")
    blocks = {tuple(k.split("-")): [] for k in FILES}
    with UD.open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            values = tuple(None if r[k] == "_" else r[k] for k in BASE+EXTRA)
            key = tuple(r["part"].split("-"))
            blocks[key].extend([(values, ("VO", "OV").index(r["order"]))]*int(r["count"]))
    return build(BASE+EXTRA, len(BASE), ("VO", "OV"), blocks, "es_ancora", "fr_gsd",
                 ("ro_rrt", "pt_bosque", "en_ewt"), "order")


def synthetic(seed, case="compatible"):
    if case not in CASES:
        raise ValueError(case)
    rng = np.random.default_rng(seed)
    roles = tuple(f"{'primary' if i < 4 else 'context'}.{i}" for i in range(9))
    blocks = {}
    for domain, stage, n in (("A", "dev", 400), ("B", "dev", 200), ("C", "dev", 200),
                             ("C", "test", 200)):
        x = rng.integers(0, 2, (n, 9))
        y = x[:, [1, 4, 7]].prod(axis=1)
        if case == "noise" or case == "bad_source" and domain != "A":
            y = np.random.default_rng(100*seed+len(blocks)).permutation(y)
        elif case == "shift" and domain == "C":
            y = (1-x[:, 1])*x[:, 4]*x[:, 7]
        elif case == "permuted" and stage == "test":
            x[:, 4:] = np.random.default_rng(seed+1).permutation(x[:, 4:])
        blocks[domain, stage] = list(zip(x, y))
    return build(roles, 4, ("ordinary", "exception"), blocks, "A", "B", ("C",), "response")


def stats(base, pred, y):
    return dict(correct=int((pred == y).sum()), ordinary=int(((pred == y) & (y == 0)).sum()),
                exceptions=int(((pred == y) & (y == 1)).sum()), **asdict(balance(base, pred, y)))


def evaluate(study):
    model = Extension(study.world, study.train, study.core)
    axis = model.axis
    controls = {k: SemanticModel(study.train, k) for k in ("linear", "uniform", "adaptive")}
    result = dict(terms=model.terms, tested=model.tested, status=model.reason,
                  train=len(study.train.records), witness=len(study.witness.records),
                  observed=len(study.world.facts), model=model.key, destinations={})
    if axis:
        result["axis"] = dict(term=[v for j, v in axis.term], label=model.view.classes[axis.label],
                              fit=asdict(axis.balance), rank_before=axis.rank, rms=axis.rms,
                              max_inner_product=axis.orthogonality)
    for domain, (local, test) in study.destinations.items():
        gate = model.validate(study.world, study.witness, local)
        pred = {mode: model.ablation(test, gate, mode) for mode in ("base", "projected", "extended")}
        pred["gated"] = model.predict(test, gate)
        pred["majority"] = np.full(len(test.records), np.bincount(study.train.labels).argmax())
        for method, control in controls.items():
            pred[method] = control.scores(test).argmax(1)
        y = study.truth[domain]
        result["destinations"][domain] = dict(
            dev=len(local.records), n=len(y), exceptions=int(y.sum()), allowed=gate.passed,
            replication=asdict(gate.replication), local=asdict(gate.local),
            scores={k: stats(pred["base"], v, y) for k, v in pred.items()},
            trace=digest({k: v.tolist() for k, v in pred.items()}))
    return result


def run():
    return dict(ud=evaluate(treebanks()),
                synthetic={str(seed): {case: evaluate(synthetic(seed, case)) for case in CASES}
                           for seed in SEEDS})


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
