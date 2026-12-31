"""The externally pinned Stage 3/4 input groups are needed only to reproduce the experiment."""

from hashlib import sha256
from pathlib import Path

from hmce.schema import LABELS as EXTERNAL
from hmce.vsa2_stage3 import native_input as source
from hmce.vsa2_stage3.corpus import TEMPLATES, rows
from hmce.vsa2_stage4 import concepts, corpus

from ..schema import LABELS

PIN = "03a4aa7f2919eed10a64e9b76cdfe6b1599df980"
REWRITE = (
    "For this purpose we must rule out {p}.",
    "As for {p}, the panel takes no position.",
    "The committee confirms the presence of {p}.",
    "Some observers report {p}, while others deny it.",
)


def check_source():
    h = sha256()
    for path in sorted(Path(source.__file__).parent.glob("*.py")):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(path.name.encode() + b"\x00" + sha256(data).digest())
    if (
        h.hexdigest()
        != "c332c47c86ec88f8f0d16605133cddd9c7657f15b3e3ffd1197a43ba3664cadd"
        or tuple(LABELS) != tuple(EXTERNAL)
    ):
        raise ValueError(f"Expected HMCE2 at {PIN}")
    for mod, pin in [
        (corpus, "afeb2a50b786cf49dda109f82b84c23e30615d01ca273659a3c797a749384bd6"),
        (concepts, "48d2abaa881dbd1fb05d61df146a477fcff0576629b0ccff4adeb7de9abe2d74"),
    ]:
        if (
            sha256(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != pin
        ):
            raise ValueError(f"Expected HMCE2 at {PIN}")


def records():
    check_source()
    items = list(rows())
    glosses = [
        s.split("|")
        for s in Path(__file__).with_name("grounding.txt").read_text().splitlines()
    ]
    if tuple(g[0] for g in glosses) != tuple(LABELS) or any(
        len(g) != 4 for g in glosses
    ):
        raise ValueError("expected three annotated descriptions per category")
    stems = [*corpus.NEW]
    for axis, entry in enumerate(glosses):
        stems.extend(corpus.PHRASES[axis])
        stems.extend(entry[1:])
        for split, phrases, wrappers in [
            ("extra", entry[1:], TEMPLATES),
            ("new", [corpus.NEW[axis]], TEMPLATES),
            ("rewrite", [corpus.NEW[axis]], REWRITE),
        ]:
            for n, stem in enumerate(phrases):
                # NEW and rewrite are paired measurements on the very same content.
                group = f"{'extra' if split == 'extra' else 'new'}-{axis}-{n}"
                for state, wrapper in enumerate(wrappers):
                    items.append(
                        {
                            "id": f"{split}-{axis}-{n}-{state}",
                            "group": group,
                            "axis": axis,
                            "state": state,
                            "split": split,
                            "text": wrapper.format(p=stem),
                        }
                    )
    if len({s.casefold() for s in stems}) != len(stems) or len(
        {r["text"] for r in items}
    ) != len(items):
        raise ValueError("duplicate stem or clause")
    return items


def context_rows():
    # The added supervision is exclusively about scope. Use the same stems
    # for every decision, including neutral, mixed and competing readings.
    frames = (
        TEMPLATES,
        (
            "We exclude {p} from consideration.",
            "We remain neutral about {p}.",
            "We confirm {p} as present.",
            "We found conflicting opinions about {p}.",
        ),
        (
            "The team rejected {p} and accepted something else.",
            "The team left {p} undecided.",
            "The team accepted {p} and rejected something else.",
            "The team reported both acceptance and rejection of {p}.",
        ),
        (
            "The results rule out {p}.",
            "They took no position on {p}.",
            "They confirm the presence of {p}.",
            "Some members support {p} while others deny it.",
        ),
    )
    items = []
    for i in range(0, 64, 4):
        stem = corpus.PHRASES[i][0]
        for j, frame in enumerate(frames):
            for state, t in enumerate(frame):
                items.append(
                    {
                        "split": "context",
                        "group": f"{i}-0",
                        "frame": j,
                        "state": state,
                        "text": t.format(p=stem),
                    }
                )
    for axis, stem in enumerate(corpus.NEW):
        for state, t in [
            (0, "In the final vote they rejected {p}, yet accepted the alternative."),
            (2, "In the final vote they accepted {p}, yet rejected the alternative."),
            (-1, "At the latest meeting they discussed {p}."),
        ]:
            items.append(
                {
                    "split": "mention" if state < 0 else "switch",
                    "group": f"new-{axis}-0",
                    "axis": axis,
                    "state": state,
                    "text": t.format(p=stem),
                }
            )
    return items
