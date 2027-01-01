"""HKB-11. Matched role pairs and disjoint controller calibration on CPU Flat."""

from .mesh_attention_capture import chemistry, verify_probe
from .mesh_capture import read, run_capture
from .mesh_error_capture import corpus as original

SEEDS = (13301, 13317)
ANCHORS = ("lathe", "dryer", "kiln", "shredder")
TUNING = ("chiller", "mixer", "blower", "feeder", "mill", "washer")
HELD = ("press", "crusher", "cutter", "grinder", "printer", "loader")

# Every topic has both roles. Tuning and test have no identical sentence frames.
SUPPORT = (
    "We expect the {x} to slow down before the next shift.",
    "One inspector calls the {x} unsafe while another sees no risk.",
)
CALIBRATION = (
    "The {x} will probably run more slowly by the start of the next shift.",
    "Two inspectors disagree over whether the {x} is dangerous or safe.",
)
TEST = (
    "By the next shift the {x} is likely to lose speed.",
    "The first inspector reports danger at the {x}, but the second denies it.",
)


def corpus(seed, *, replication):
    for part, topic, text in original(seed, replication=()):
        if part != "test":
            yield part, topic, text
    for part, topics, forms in (
        ("support", ANCHORS, SUPPORT),
        ("tune", TUNING, CALIBRATION),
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
