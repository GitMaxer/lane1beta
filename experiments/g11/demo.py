"""Two independently learned frames on one HKB. Only paired landmarks link them."""
import json
import numpy as np
from hkb.connectome import Builder, Connectome
from hkb.coordinates import Axis
from hkb.witness import Source
from goa.atlas import Interpreter, State, Question, Term
from goa.assembly import assemble
from goa.synthesis import Samples, Task, rows, synthesize
from goa.transport import Anchors
from goa.transition import Transition


ROTATION = np.array([[.8, -.6], [.6, .8]])


def sensor_b(x, rng):
    return np.column_stack((x[:, :2]@ROTATION, rng.uniform(-.7, .7, len(x))))


def learn(which, seed):
    rng = np.random.default_rng(seed)
    raw = Axis("reading/"+which, "v1", "line", "1", 3)
    task = Task("response/"+which, "demo", (raw,), Axis("effect", which, "line", "1", 6))
    matrix = rng.normal(size=(2, 6))

    def make(index, n):
        # The third input is unrelated noise. Chambers have different sensors.
        x = rng.uniform(-1., 1., (n, 3))
        u, v = (x[:, :2] if which == "A" else x[:, :2]@ROTATION.T).T
        z = np.column_stack((u, v if which == "A" else v+.5*u*u))
        y = z@matrix + rng.normal(0., .0002, (n, 6))
        prefix = f"{which}/{index}"
        return Samples(task, Source(prefix), tuple(f"{prefix}/{i}" for i in range(n)), x, y)
    return synthesize(make(0, 144), make(1, 72)).audit(make(2, 96))


def run():
    a, b = learn("A", 36001), learn("B", 36002)
    rng = np.random.default_rng(36003)
    def anchors(index, n, scale):
        raw = rng.uniform(-scale, scale, (n, 3))
        left = a.encode(raw, task=a.frame.task)
        right = b.encode(sensor_b(raw, rng), task=b.frame.task)
        return Anchors(tuple(f"common{index}.{i}" for i in range(n)), rows(left), rows(right),
                       (f"alignment{index}",))
    link = Transition.learn(a.axis, b.axis, anchors(0, 144, .7), anchors(1, 72, .55),
                            anchors(2, 96, .55), tolerance=.01)

    # A new item has only A and the alternatives have only B. They have
    # different identifiers, with an independent ordering of candidates.
    x = rng.uniform(-.55, .55, (48, 3))
    rx = sensor_b(x, rng)
    perm = rng.permutation(len(x))
    builder = Builder()
    left, right = [], []
    for name, chart, indices, ids in (("A", a, range(len(x)), left), ("B", b, perm, right)):
        for i in indices:
            key = builder.register("reader/"+name, str(len(ids)), "sample")
            values = x[i] if name == "A" else rx[i]
            chart.frame.task.inputs[0].attach(builder, key, values, sources=("read/"+name,))
            ids.append(key)
    base = builder.freeze()
    before = base.pack()
    engine, state = Interpreter(), State(2)
    first = assemble(engine, base, a, left, state)
    second = assemble(engine, first.graph, b, right, state)
    full = second.graph
    graph = Connectome.unpack(full.pack(), expected=full.version)
    goal = Question("paired sensor", "demo", (Term(b.axis, required=True),))

    def ranking(snapshot, i, aligned):
        return engine.rank(snapshot, goal, state, left[i], right,
                           bridge=(a.axis, b.axis, link) if aligned else None)

    guesses = [ranking(graph, i, True).best for i in range(len(x))]
    no_map = [ranking(graph, i, False).best for i in range(len(x))]
    dropped = {group: ranking(graph.without(group), 0, True).status
               for group in ("A/0", "B/2", "alignment1", "read/A")}
    unrelated = graph.without("other")
    return dict(widths=[a.frame.rank, b.frame.rank], raw_inputs=[3, 3], effect_channels=6,
                bridge=[chart.frame.patches[0].basis.kind for chart in (link.forward, link.inverse)],
                count=len(left), unaligned=sum(v is not None for v in no_map),
                correct=sum(key == right[i] for i, key in enumerate(np.array(guesses)[perm])),
                unanswered=sum(v is None for v in guesses), unchanged=before == base.pack(),
                revoked=dropped, unrelated=ranking(unrelated, 0, True).best == guesses[0],
                observed_facts=sum(v.kind == "observation" for v in graph.rows.values()),
                chart_nodes=sum(v.kind == "coordinate_system" for v in graph.rows.values()))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
