"""Small instrument panels for U07. Masking actually removes the target facts."""
from hkb.core import Map, Role, Fact
from hkb.measurement import Measurement, Correlations, MeasurementMap


def cases(laws, source, data, *, hide=None, lineage=None, indices=None, labels=None):
    """data[role] = (unit, values, standard uncertainties)."""
    hidden = hide if isinstance(hide, tuple) else (hide,)
    roles = tuple(Role(k, "sample", k) for k in data)
    if indices is None:
        indices = range(len(next(iter(data.values()))[1]))
    subjects = [f"{source}.{i}" for i in (indices if labels is None else labels)]
    facts, readings, corrs = [], [], []
    for subject, i in zip(subjects, indices, strict=True):
        ids = []
        for k, (unit, values, u) in data.items():
            if k in hidden:
                continue
            key = subject+"."+k
            facts.append(Fact(key, "lab", subject, k, key, source+"/"+k))
            readings.append(Measurement(key, float(values[i]), unit, float(u[i]), "1",
                                        (lineage or {}).get(k, ())))
            ids.append(key)
        corrs.append(Correlations.independent(ids))
    world = Map({**dict.fromkeys(subjects, "sample"), **{f.obj: f.role for f in facts}},
                roles, tuple(facts))
    layer = MeasurementMap(world, readings, laws)
    return tuple((layer, "lab", s, c) for s, c in zip(subjects, corrs))
