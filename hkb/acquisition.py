"""One-question acquisition. Callers expose only currently measurable paths."""
from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Request:
    scope: str
    subject: str
    path: tuple[str, ...] | None
    gain_bits: float
    alternatives: tuple[tuple[int,float], ...]
    status: str


def _entropy(p):
    return -(p*np.log2(np.maximum(p,1e-300))).sum(axis=-1)


def recommend(model, panel, accessible):
    """Rank missing fields by predictive disagreement, using only training frequencies.

    One batched counterfactual inference per field. No held-out responses in the API.
    """
    model.check(panel)
    if len(accessible)!=len(panel.records):
        raise ValueError("one set of measurable fields per query")
    choices = [[] for _ in panel.records]
    paths = panel.view.inputs
    for row,fields in zip(panel.records,accessible):
        if any(type(j) is not int or not 0<=j<len(paths) or row[j] is not None for j in fields):
            raise ValueError("only missing fields may be acquired")
    for j,levels in enumerate(model.space.levels):
        index = [i for i,fields in enumerate(accessible) if j in fields]
        if not index or len(levels)<2:
            continue
        def select(seq):
            return tuple(seq[i] for i in index)
        part = replace(panel, records=select(panel.records), queries=select(panel.queries),
                       targets=select(panel.targets), evidence=select(panel.evidence))
        def evaluate(value):
            proposed=tuple(row[:j]+(value,)+row[j+1:] for row in part.records)
            scores=model.scores(replace(part,records=proposed))
            mass=np.exp((scores-scores.max(axis=1,keepdims=True))*len(model.levels))
            return mass/mass.sum(axis=1,keepdims=True)
        predictions=np.stack([evaluate(v) for v in levels])
        frequency=model.space.centers[j]
        mixture=np.einsum("k,knm->nm",frequency,predictions)
        gain=_entropy(mixture)-frequency@_entropy(predictions)
        for i,v in zip(index,gain):
            choices[i].append((j,max(0.,float(v))))
    result=[]
    for q,options in zip(panel.queries,choices):
        j,best=max(options,key=lambda item:item[1],default=(None,0.))
        useful=best>1e-12
        result.append(Request(q.scope,q.subject,paths[j] if useful else None,best,
                              tuple(options),"ask" if useful else "no_gain"))
    return tuple(result)
