"""HKB-10: four sequential updates, paraphrases and a disjoint transfer panel."""

from .mesh_attention_capture import chemistry, verify_probe
from .mesh_capture import TEMPLATES, TOPICS, read, run_capture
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


if __name__ == "__main__":
    run_capture(SEEDS, (), chemistry, prompts=corpus)
