"""HKB-13. Separate verification topics, fresh owners and transfer prompts."""

from .mesh_attention_capture import chemistry, verify_probe
from .mesh_capture import read, run_capture
from .mesh_selectivity_capture import ANCHORS
from .mesh_selectivity_capture import corpus as previous

SEEDS = (13701, 13717)
VERIFY = ("sorter", "dispenser", "roaster", "pulverizer")
HELD = ("planer", "baler", "polisher", "refiner", "spinner", "stacker")
CHECK = (
    "The team expects lower speed from the {x} on the following shift.",
    "The safety officers disagree on whether the {x} presents a hazard.",
)
TEST = (
    "The operator expects the {x} to run more slowly during the next shift.",
    "A technician describes the {x} as dangerous, but a colleague calls it safe.",
)


def corpus(seed, *, replication):
    for part, topic, text in previous(seed, replication=()):
        if part not in ("revisit", "transfer"):
            yield part, topic, text
    for part, topics, forms in (
        ("verify", VERIFY, CHECK),
        ("revisit", ANCHORS, TEST),
        ("transfer", HELD, TEST),
    ):
        for topic in topics:
            for form in forms:
                yield part, topic, form.format(x=topic)


def load(path):
    data, meta = read(path, seeds=SEEDS, replication=(), prompts=corpus)
    verify_probe(meta)
    return data, meta


if __name__ == "__main__":
    run_capture(SEEDS, (), chemistry, prompts=corpus)
