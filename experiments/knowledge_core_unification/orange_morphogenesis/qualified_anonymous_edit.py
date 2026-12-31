"""M437 independent applicability qualification of anonymous edit signatures.
Catalog existence is insufficient. Calibrate only on separate observed
queries, dedup each source group per rule, and freeze before held corpus.
No role ID enters selection or gate. A rejected rule never falls back to
another candidate; absence of evidence yields refusal.
"""
from collections import defaultdict
from dataclasses import dataclass
from .anonymous_edit_catalog import AnonymousEditCatalog,BoundEpisode
from .ordered_leaf_operator import Rule,_seq,_rank
@dataclass(frozen=True)
class RuleEvidence:
    rule:Rule
    group:str
    correct:bool
@dataclass(frozen=True)
class Applicability:
    qualified:frozenset
    fit_counts:dict
    cal_counts:dict

def select(catalog,episode,query):
    if type(catalog)is not AnonymousEditCatalog or type(episode)is not BoundEpisode:raise ValueError('explicit anonymous episode')
    q=_seq(query);p=episode.predict(q)
    if p.output is None:return None,None
    choices=[r for r in episode.rules if r.apply(q)==p.output]
    if not choices:raise ValueError('source episode mismatch')
    return max(choices,key=lambda r:_rank(r,catalog.support[r][0])),p.output

def qualify(fit,cal,*,min_support=3):
    fit,cal=tuple(fit),tuple(cal)
    if min_support<2 or any(type(r)is not RuleEvidence or not r.group or type(r.correct)is not bool for r in fit+cal):raise ValueError('explicit independent applicability evidence')
    if {r.group for r in fit}&{r.group for r in cal}:raise ValueError('applicability source groups overlap')
    def counts(rows):
        d=defaultdict(dict)
        for r in rows:
            if r.group in d[r.rule]and d[r.rule][r.group]!=r.correct:raise ValueError('contradictory duplicate source evidence')
            d[r.rule][r.group]=r.correct
        return {r:(sum(g.values()),len(g))for r,g in d.items()}
    a,b=counts(fit),counts(cal);eligible=frozenset(r for r,(yes,n)in a.items()if yes==n and n>=min_support and b.get(r,(0,0))[0]==b.get(r,(0,0))[1]and b.get(r,(0,0))[1]>=min_support)
    return Applicability(eligible,a,b)

def predict(catalog,episode,query,admission):
    rule,out=select(catalog,episode,query);return out if rule in admission.qualified else None

@dataclass(frozen=True)
class HierarchicalApplicability:
    specific:Applicability
    families:frozenset
    family_fit:dict
    family_cal:dict

def family(rule):return (rule.remove,rule.append)

def qualify_hierarchical(fit,cal,*,min_specific=3,min_family=8):
    fit,cal=tuple(fit),tuple(cal);specific=qualify(fit,cal,min_support=min_specific)
    if min_family<min_specific:raise ValueError('family support must be at least as strict')
    def counts(rows):
        d=defaultdict(dict)
        for r in rows:
            k=family(r.rule)
            if r.group in d[k]and d[k][r.group]!=r.correct:raise ValueError('contradictory family source witness')
            d[k][r.group]=r.correct
        return {k:(sum(dct.values()),len(dct))for k,dct in d.items()}
    a,b=counts(fit),counts(cal);frozen=frozenset(k for k,(g,n)in a.items()if g==n and n>=min_family and b.get(k,(0,0))[0]==b.get(k,(0,0))[1]and b.get(k,(0,0))[1]>=min_family)
    return HierarchicalApplicability(specific,frozen,a,b)

def predict_hierarchical(catalog,episode,query,admission):
    # The *same* candidate output must be independently qualified at its
    # specific context or pooled edit family; no search for another answer.
    rule,out=select(catalog,episode,query)
    if rule is None:return None
    if rule in admission.specific.qualified or family(rule)in admission.families:return out
    return None
