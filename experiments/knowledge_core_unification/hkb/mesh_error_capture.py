"""HKB-09: held native owners with new phrasings and twice as many test pairs."""

from .mesh_attention_capture import chemistry, verify_probe
from .mesh_capture import TEMPLATES, TOPICS, read, run_capture

SEEDS = (12901, 12917, 12929)


def corpus(seed, *, replication):
    """16 fit, 8 calibration, 16 test. No phrase used in HKB-08."""
    for (part, names), n in zip(TOPICS, (8, 4, 8), strict=True):
        forms = (
            (("forecast", 1), ("metaphor", 3))
            if part == "test"
            else (("warning", 1), ("hypothesis", 3))
        )
        for topic in names[:n]:
            for family, form in forms:
                yield part, topic, TEMPLATES[family][part][form].format(x=topic)


def load(path):
    data, meta = read(path, seeds=SEEDS, replication=(), prompts=corpus)
    verify_probe(meta)
    return data, meta


if __name__ == "__main__":
    run_capture(SEEDS, (), chemistry, prompts=corpus)
