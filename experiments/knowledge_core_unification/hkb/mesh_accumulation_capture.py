"""HKB-10: four sequential updates, paraphrases and a disjoint transfer panel."""

from .contract import encode, require
from .mesh_attention_capture import chemistry, verify_probe
from .mesh_capture import TEMPLATES, TOPICS, capture, disposable_flat, read, run_capture
from .mesh_error_capture import corpus as original

SEEDS = (13101, 13117)


def corpus(seed, *, replication):
    for part, topic, text in original(seed, replication=()):
        if part != "test":
            yield part, topic, text
    topics = dict(TOPICS)["test"]
    for part, names, forms in (
        ("support", topics[:4], (("forecast", 1), ("metaphor", 3))),
        ("revisit", topics[:4], (("forecast", 0), ("metaphor", 2))),
        ("transfer", topics[4:], (("warning", 0), ("hypothesis", 2))),
    ):
        for topic in names:
            for family, form in forms:
                yield part, topic, TEMPLATES[family]["test"][form].format(x=topic)


def load(path):
    data, meta = read(path, seeds=SEEDS, replication=(), prompts=corpus)
    verify_probe(meta)
    return data, meta


def check_sample(assets, traces, seed):
    """Repeat the first pair of every panel with the installed default Flat.

    Encode all prompts before sampling so the initial state includes the same
    vocabulary. Compare against an independently verified full local capture.
    """
    data, meta = load(traces / f"mesh-{seed}.npz")
    require(seed in SEEDS and meta["seed"] == seed, "reference seed")
    indices = (0, 16, 24, 32, 40)
    expected = ("fit", "cal", "support", "revisit", "transfer")

    def select(_owner, cues, _array):
        selected = [cues[i] for i in indices]
        require(tuple(row[0] for row in selected) == expected, "changed panels")
        return selected

    with disposable_flat(assets, seed) as (core, torch):
        observed, current = capture(
            core, seed, torch, replication=(), prompts=corpus, select_cues=select
        )
        probe = chemistry(core, current["owner"], torch)
    rows = [2 * i + j for i in indices for j in (0, 1)]
    require(current["owner"] == meta["owner"], "initial state changed")
    require(encode(probe) == encode(meta["probe"]), "chemistry changed")
    require(
        current["witnesses"] == [meta["witnesses"][i] for i in rows]
        and observed.tobytes() == data[rows].tobytes(),
        "default Mesh sample changed",
    )
    return {"seed": seed, "pairs": len(indices), "ticks": current["ticks"]}


if __name__ == "__main__":
    run_capture(SEEDS, (), chemistry, prompts=corpus)
