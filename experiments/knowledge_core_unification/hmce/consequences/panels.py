"""Stimuli only. Neither lesson order nor string keys enter the two learners."""

import re
from pathlib import Path

from ..schema import LABELS

# Directions in degrees, increasing around the positive axis from the initial
# ray. A clock in the second plane is read counterclockwise from twelve.
AZIMUTH = [
    "east",
    "northeast",
    "north",
    "northwest",
    "west",
    "southwest",
    "south",
    "southeast",
]
DIAL = [
    "noon",
    "ten-thirty",
    "nine",
    "seven-thirty",
    "six",
    "four-thirty",
    "three",
    "one-thirty",
]
COMMANDS = {
    "source_yaw": [f"yaw {45 * i} degrees" for i in range(8)],
    "source_pitch": [f"pitch {45 * i} degrees" for i in range(8)],
    "demo_yaw": [f"face {x}" for x in AZIMUTH],
    "demo_pitch": [f"point toward {x}" for x in DIAL],
    "test_yaw": [f"look {x} now" for x in AZIMUTH],
    "test_pitch": [f"aim for {x} please" for x in DIAL],
}
COLUMNS = ("start", "finish", "lesson", "before", "after", "query")


def words(strings):
    return set(re.findall(r"[a-z]+|[0-9]+", " ".join(strings).casefold()))


def panels(supervised):
    lines = (
        Path(__file__)
        .with_name("episodes.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    rows = [line.split("|") for line in lines]
    if tuple(r[0] for r in rows) != LABELS:
        raise ValueError("one row for each of the 64 HMCE concepts")
    data = dict(zip(COLUMNS, list(zip(*rows, strict=True))[1:], strict=True))
    old = words(supervised)
    overlap = words(data["query"]) & old
    if overlap:
        raise ValueError(f"shared supervised words: {sorted(overlap)}")
    if len(set(data["lesson"] + data["query"])) != 128:
        raise ValueError("repeated utterance")
    source = words(COMMANDS["source_yaw"] + COMMANDS["source_pitch"])
    for prefix in ("demo", "test"):
        if source & words(COMMANDS[prefix + "_yaw"] + COMMANDS[prefix + "_pitch"]):
            raise ValueError("command leakage")
    groups = {**data, **COMMANDS}
    with Path(__file__).with_name("derivations.txt").open(encoding="utf-8") as f:
        labels, challenge = zip(*(line.strip().split("|") for line in f), strict=True)
    vocab = old | words(s for column in groups.values() for s in column)
    if (
        labels != LABELS
        or len(set(challenge)) != len(LABELS)
        or words(challenge) & vocab
    ):
        raise ValueError(
            f"invalid lexical challenge: {sorted(words(challenge) & vocab)}"
        )
    objects = (
        Path(__file__)
        .with_name("distractors.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    if (
        len(set(objects)) != 64
        or len(objects) != 64
        or words(objects) & words(challenge)
    ):
        raise ValueError("invalid negative controls")
    unseen = (
        Path(__file__).with_name("unseen.txt").read_text(encoding="utf-8").splitlines()
    )
    if (
        len(unseen) != 64
        or len(set(unseen + objects)) != 128
        or words(unseen) & words(challenge)
    ):
        raise ValueError("invalid held distractors")
    return {**groups, "challenge": challenge, "objects": objects, "unseen": unseen}
