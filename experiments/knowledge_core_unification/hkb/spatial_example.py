"""Synthetic two-facet handoff to Stream A. Run from the repository root."""
from dataclasses import asdict
from itertools import product

from .contract import SPATIAL_EVENT, SPATIAL_QUERY, encode
from .example import new_body, packet, vertex, witness


def query(x, y, level=30, **fields):
    # The caller supplies only the source side. The output type is learned.
    return packet("held", version=SPATIAL_QUERY,
                  levels={"agent": level, "metaphor": 12},
                  micro={"agent": vertex(x), "metaphor": vertex(y)}, **fields)


def observation(x, y, group, level, *, revision=0, shift=0, partition="fit"):
    return witness(
        f"pair-{x}-{y}-{group}", group, event=f"{partition}-p{x}{y}", revision=revision,
        partition=partition,
        version=SPATIAL_EVENT, before={"agent": vertex(x), "metaphor": vertex(y)},
        before_levels={"agent": level, "metaphor": 12},
        after={"goal": vertex((x - y + shift) % 3)}, after_levels={"goal": 63 - level},
    )


def populate(body):
    receipts = []
    for k, (x, y) in enumerate(product(range(3), repeat=2)):
        if (x, y) == (2, 1):
            continue
        for partition, groups in [("fit", ("first", "second")), ("validate", ("third", "fourth"))]:
            for group in groups:
                change = body.write(observation(x, y, group, 7*k, partition=partition))
                receipts.append(change.receipt)
    return receipts


def demo():
    body = new_body()
    populate(body)
    cue = query(2, 1)
    result = body.spatial(cue)
    vector, *masks = result.readout()
    return dict(cue_bytes=len(result.field.pack()), size=vector.size, masks=masks,
                evidence=result.evidence.status, status=result.status,
                predictions=list(map(asdict, result.predictions)),
                skipped=result.skipped, allocation=body.allocation())


if __name__ == "__main__":
    print(encode(demo()).decode())
