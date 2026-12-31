"""M425: anonymous observed operator acquisition from independent examples.
A catalog stores repeated opaque edits, not role names or token answers.
An episode supplies example transformations; all examples must entail a
catalog rule. Query applies only if the resulting prediction is unique.
Qualification proves an edit exists, not that every possible input belongs
to that latent transformation; held accuracy and abstention must be measured.
"""
from collections import Counter
from dataclasses import dataclass
from .ordered_leaf_operator import _candidate,_seq,_observations

@dataclass(frozen=True)
class AnonymousPrediction:
    output:tuple[int,...]|None
    status:str
    agreeing_rules:int

@dataclass(frozen=True)
class BoundEpisode:
    source_inputs:tuple
    rules:tuple
    def predict(self,query):
        query=_seq(query)
        if query in self.source_inputs:raise ValueError('query must not duplicate demonstration source')
        result={r.apply(query)for r in self.rules if r.apply(query)is not None}
        if not result:return AnonymousPrediction(None,'insufficient',len(self.rules))
        if len(result)!=1:return AnonymousPrediction(None,'ambiguous',len(self.rules))
        return AnonymousPrediction(next(iter(result)),'unique',len(self.rules))

class AnonymousEditCatalog:
    def __init__(self,fit,cal,protected,*,min_fit=3,min_cal=2,min_protected=2):
        data=tuple(map(_observations,(fit,cal,protected)))
        if len({x for p in data for x,y in p})!=sum(map(len,data)):raise ValueError('independent source panels required')
        counts=[Counter(r for x,y in p for r in set(_candidate(x,y)))for p in data]
        self.rules=tuple(sorted(r for r,n in counts[0].items()if n>=min_fit and counts[1][r]>=min_cal and counts[2][r]>=min_protected))
        self.support={r:tuple(c[r]for c in counts)for r in self.rules}
    def bind(self,demonstrations):
        d=_observations(demonstrations)
        # No role labels, rule IDs, target tokens or desired output.
        consistent=tuple(r for r in self.rules if all(r.apply(x)==y for x,y in d))
        return BoundEpisode(tuple(x for x,y in d),consistent)
    def predict(self,query,demonstrations):return self.bind(demonstrations).predict(query)
