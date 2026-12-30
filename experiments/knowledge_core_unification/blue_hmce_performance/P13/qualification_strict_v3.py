"""Strict P13 numeric domain companion, never promotes a prior refusal.
Detached normalized receipt evaluator only; no source or native authority.
"""
from qualification_strict_v2 import evaluate_strict_v2
from qualification_strict import _bounded
import math

MAX_EXACT_INT=(1<<53)-1
NUMERIC=("applied","tolerance","lessons","ticks","positions","scored")

def invalid_numeric_dose_paths(study):
    """Only numeric domain checks; other existing predicates remain unchanged.

    Missing data is left to the original conservative evidence evaluator.
    Exact nonnegative integer domain prevents lossy float conversion and
    math.isfinite overflow on arbitrary large integers.
    """
    _bounded(study)
    bad=[]
    def check(v,path):
        if type(v)is int and not 0<=v<=MAX_EXACT_INT:
            bad.append(path)
        elif type(v)is float and (not math.isfinite(v) or v<0):
            bad.append(path)
    for name,arm in study["arms"].items():
        dose=arm.get("dose")
        if type(dose)is not dict:
            continue
        for key in NUMERIC:
            check(dose.get(key),f"{name}/dose/{key}")
        aux=dose.get("auxiliary")
        if type(aux)is dict:
            if len(aux)>128:
                bad.append(f"{name}/dose/auxiliary-count")
            else:
                for key,value in aux.items():
                    if type(key)is not str or len(key)>128:
                        bad.append(f"{name}/dose/auxiliary-key")
                    else:
                        check(value,f"{name}/dose/auxiliary/{key}")
    return tuple(sorted(set(bad)))

def evaluate_strict_v3(study,*,adapter_verified=False):
    bad=invalid_numeric_dose_paths(study)
    if not bad:
        return evaluate_strict_v2(study,adapter_verified=adapter_verified)
    # No attempt to evaluate malformed scientific evidence or manufacture
    # native receipt outcomes. Refusal includes only the explicitly invalid
    # data domain and declared comparison roster.
    comparisons=study.get("comparisons")
    if type(comparisons)is not list or len(comparisons)>32:
        raise ValueError("bounded comparison inventory")
    out=[]
    for c in comparisons:
        if type(c)is not dict or type(c.get("candidate"))is not str or type(c.get("controls"))is not list or len(c["controls"])>32 or not all(type(k)is str for k in c["controls"]):
            raise ValueError("bounded declared comparison roster")
        out.append(dict(candidate=c["candidate"],controls=list(c["controls"]),
                        tests={"p13v3/representable_numeric_dose":"FAIL"},
                        invalid_numeric_dose_paths=list(bad),
                        verdict="NOT_QUALIFIED",release_permitted=False))
    return dict(study=study.get("study"),claim_boundary=study.get("claim_boundary"),
                facts={},direct_acquisition=None,comparisons=out,
                invalid_numeric_dose_paths=list(bad),release_permitted=False)
