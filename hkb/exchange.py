"""Offline, version-pinned JSON exchange. Replies never enter Frontier.review or Map."""
from dataclasses import asdict, dataclass
import json
from .core import canonical, digest, _names

SCHEMA = "hkb.questions/1"


@dataclass(frozen=True)
class Teacher:
    name: str
    release: str
    rights: str
    lineage: tuple

    def __post_init__(self):
        if type(self.lineage) is not tuple or not self.lineage:
            raise ValueError("declare upstream groups")
        _names(self.name, self.release, self.rights, *self.lineage)
        if len(set(self.lineage)) != len(self.lineage):
            raise ValueError("duplicate group")


@dataclass(frozen=True)
class Prompt:
    key: str
    scope: str
    relation: str
    inputs: tuple
    choices: tuple
    question: str


def prompt(search):
    """Export the pending case, without the rule, predicted label, scores or truth."""
    request = search.ask()
    if request is None:
        raise ValueError("no open question")
    src = search.frontier.sources[request.side]
    panel = src.pool
    view = panel.view
    q = panel.queries[request.row]
    features = tuple(zip(view.inputs, panel.records[request.row], strict=True))
    text = ("В каком порядке встречаются глагол и объект в исходном предложении?"
            if view.relation == "order" and view.classes == ("VO", "OV")
            else f"Каково значение «{view.relation}» в этом случае?")
    key = digest([request.plan, request.step, src.key, q.subject, features])
    return Prompt(key, q.scope, view.relation, features, view.classes, text)


@dataclass(frozen=True)
class Candidate:
    batch: str
    question: str
    source: Teacher
    answer: str | None


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON key")
    return result


class Exchange:
    """One frozen batch for several teachers. Export and collect in arbitrary order."""
    def __init__(self, questions, teachers):
        self.questions, self.teachers = tuple(questions), tuple(teachers)
        if (not self.questions or not self.teachers
                or len({q.key for q in self.questions}) != len(self.questions)
                or len({t.name for t in self.teachers}) != len(self.teachers)):
            raise ValueError("empty or duplicate questions or sources")
        self.key = digest([SCHEMA, [asdict(q) for q in self.questions],
                           [asdict(t) for t in self.teachers]])
        self._received = {}

    def export(self, teacher):
        if teacher not in self.teachers:
            raise ValueError("unknown teacher")
        return canonical(dict(schema=SCHEMA, batch=self.key, source=asdict(teacher),
                              questions=[asdict(q) for q in self.questions],
                              answers={q.key: None for q in self.questions}))

    def collect(self, teacher, payload):
        """Return the same envelope with answers filled in. Null is an abstention."""
        if teacher in self._received:
            raise ValueError("duplicate response")
        expected = json.loads(self.export(teacher))
        data = json.loads(payload, object_pairs_hook=_unique)
        if not isinstance(data, dict):
            raise ValueError("expected an object")
        answers = data.pop("answers", None)
        keys = expected.pop("answers").keys()
        if (data != expected or type(answers) is not dict or answers.keys() != keys
                or any(answers[q.key] is not None and answers[q.key] not in q.choices
                       for q in self.questions)):
            raise ValueError("wrong batch, source, question or label")
        self._received[teacher] = tuple(Candidate(self.key, q.key, teacher, answers[q.key])
                                         for q in self.questions)

    @property
    def candidates(self):
        return tuple(c for teacher in self.teachers for c in self._received.get(teacher, ()))

    def status(self, key):
        """Count connected components of declared provenance, including indirect links."""
        if not any(q.key == key for q in self.questions):
            raise ValueError("unknown question")
        groups = []
        for t in self.teachers:
            linked = [group for group in groups if any(
                set(t.lineage).intersection(u.lineage) for u in group)]
            for group in linked:
                groups.remove(group)
            groups.append({t}.union(*linked))
        rows = [c for c in self.candidates if c.question == key and c.answer is not None]
        answers = {c.answer for c in rows}
        votes = sum(any(c.source in group for c in rows) for group in groups)
        state = "conflict" if len(answers) > 1 else "candidate" if votes else "unknown"
        return dict(state=state, groups=votes, answers=sorted(answers),
                    pending=len(self.teachers)-len(self._received))
