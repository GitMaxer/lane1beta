"""HKB-12. Fresh Flat owners, held equipment and unseen sentence frames."""

from .mesh_attention_capture import chemistry, verify_probe
from .mesh_capture import read, run_capture
from .mesh_selectivity_capture import ANCHORS
from .mesh_selectivity_capture import corpus as previous

SEEDS = (13501, 13517)
HELD = ("extruder", "winder", "separator", "compactor", "sander", "agitator")
TEST = (
    "The crew predicts a drop in speed for the {x} during the coming shift.",
    "One reviewer says the {x} could cause harm and a second says it is safe.",
)


def corpus(seed, *, replication):
    for part, topic, text in previous(seed, replication=()):
        if part not in ("revisit", "transfer"):
            yield part, topic, text
    for part, topics in (("revisit", ANCHORS), ("transfer", HELD)):
        for topic in topics:
            for form in TEST:
                yield part, topic, form.format(x=topic)


def load(path):
    data, meta = read(path, seeds=SEEDS, replication=(), prompts=corpus)
    verify_probe(meta)
    return data, meta


if __name__ == "__main__":
    run_capture(SEEDS, (), chemistry, prompts=corpus)
