"""On-demand coordinates for one read. Keep raw and derived evidence separate."""
from dataclasses import asdict, dataclass
import json
from hkb.coordinates import Axis
from hkb.panels import Origin
from hkb.connectome import Builder, Connectome
from hkb.core import digest
from hkb.witness import Unresolved
from .atlas import Term, Question, State
from .synthesis import Chart, Cut, Dictionary, Frame, Patch, Quality, Support, Task


@dataclass(frozen=True)
class Local:
    parent: str
    graph: Connectome
    handle: str
    question: Question
    participants: tuple
    skipped: tuple
    state: State

    def rank(self, engine, subject, candidates):
        candidates = tuple(candidates)
        if not set((subject, *candidates)).issubset(self.participants):
            raise ValueError("outside requested panel")
        return engine.rank(self.graph, self.question, self.state, subject, candidates)


def assemble(engine, graph, chart, subjects, state, *, extra=()):
    """Attach the learned axis only in a new local snapshot for the selected IDs."""
    if not isinstance(chart, Chart):
        raise TypeError("independently audited chart required")
    subjects = tuple(subjects)
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError("distinct entities required")
    task = chart.frame.task
    if chart.origin.groups.intersection(graph.withdrawn):
        raise Unresolved("withdrawn chart")
    gains = dict(state.gains)
    if (len(task.inputs) > state.budget or chart.axis.role not in gains or
            any(a.role not in gains for a in task.inputs)):
        raise Unresolved("missing native role or insufficient assembly budget")
    question = Question(task.name, task.context, (Term(chart.axis, required=True), *extra))
    if any(t.axis.name == task.output.name for t in extra):
        raise ValueError("no response leakage")
    b = Builder(graph)
    handle = remember(b, chart)
    omitted = []
    for key in subjects:
        if not graph.active(key) or graph.rows[key].kind != "entity":
            raise ValueError("unknown entity")
        data = engine._point(graph, key, (*task.inputs, chart.axis))
        if chart.axis in data:
            raise ValueError("duplicate or injected derived coordinate")
        if any(data.get(a, (None,))[0] is None for a in task.inputs):
            omitted.append(key)
            continue
        vector = tuple(v for a in task.inputs for v in data[a][0])
        evidence = tuple(k for a in task.inputs for k in data[a][1])
        try:
            point = chart.encode([vector], task=task, withdrawn=graph.withdrawn)
        except Unresolved:
            omitted.append(key)
            continue
        chart.axis.attach(b, key, point[0], evidence=(handle, *evidence))
    return Local(graph.version, b.freeze(), handle, question, subjects, tuple(omitted), state)


def remember(builder, chart):
    """Persist only the approved definition. Query-time impressions stay local."""
    if not isinstance(chart, Chart):
        raise TypeError("independently audited chart required")
    if chart.origin.groups.intersection(builder.withdrawn):
        raise Unresolved("retired definition")
    parent = builder.register("goa.task", digest(asdict(chart.frame.task)), "task")
    data = ["goa.chart/1", chart.key, chart.stamps, asdict(chart.frame),
            [asdict(q) for q in chart.quality], sorted(chart.origin.subjects),
            sorted(chart.origin.facts)]
    return builder.bind("coordinate_system", [("task", parent)], data, chart.origin.groups)


def _immutable(value):
    if isinstance(value, list):
        return tuple(_immutable(item) for item in value)
    if isinstance(value, dict):
        return {k: _immutable(v) for k, v in value.items()}
    return value


def recall(graph, handle):
    """Rebuild the numerical map from data only. Recheck its content version."""
    if not graph.active(handle):
        raise Unresolved("retired or missing definition")
    record = graph.rows[handle]
    if record.kind != "coordinate_system":
        raise ValueError("not a chart")
    fmt, key, stamps, data, quality, ids, facts = _immutable(json.loads(record.payload))
    if fmt != "goa.chart/1":
        raise ValueError("unknown chart encoding")
    spec = data.pop("task")
    task = Task(spec["name"], spec["context"], tuple(Axis(**a) for a in spec["inputs"]),
                Axis(**spec["output"]))
    cut = data.pop("cut")
    patches = tuple(Patch(Dictionary(**p["basis"]), p["coefficients"], Support(**p["support"]))
                    for p in data.pop("patches"))
    frame = Frame(task, patches, Cut(**cut) if cut else None, **data)
    origin = Origin(frozenset(record.sources), frozenset(ids), frozenset(facts))
    return Chart(frame, origin, tuple(Quality(**q) for q in quality), key, stamps)
