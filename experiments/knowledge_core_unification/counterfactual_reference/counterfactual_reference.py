"""Detached parity experiment planning, historical radical9ad6d455 only.

Original mathematical kernels Program/_choose and narrow from blobs
c88084ecb49f0b9062a0d6f1137b3304b9cd09cd and
03676b75c0bec76dd75352939945f1a26b2378c9. No runtime import.
No source authority: assumes independently verified binary measurements.
"""
from dataclasses import dataclass
from itertools import combinations
from functools import reduce
from operator import xor

MAX_WORLDS=924
MAX_PROGRAMS=286
MAX_OPERATORS=12
MAX_BUDGET=15

@dataclass(frozen=True)
class Program:
    indices: tuple[int,...]
    flip: int

def compile_balanced(n=12,weight=6):
    """Fixed bounded synthetic world; no input labels or native learning."""
    if type(n) is not int or type(weight) is not int or not 3<=n<=MAX_OPERATORS or not 0<weight<n:
        raise ValueError("invalid bounded synthetic world")
    worlds=tuple(combinations(range(n),weight))
    if len(worlds)>MAX_WORLDS: raise ValueError("world budget")
    full=(1<<len(worlds))-1
    cols=tuple(sum(1<<j for j,w in enumerate(worlds) if i not in w) for i in range(n))
    programs=tuple(Program(ids,reduce(xor,(cols[i] for i in ids),0))
        for k in (2,3) for ids in combinations(range(n),k))
    return full,programs

def _mask(x):
    return type(x) is int and x>=0 and x.bit_length()<=MAX_WORLDS

def _state(live,spent,remaining=None):
    if not _mask(live) or not _mask(spent) or spent&~live:
        raise ValueError("invalid masks")
    if remaining is not None and (type(remaining) is not int or not 1<=remaining<=MAX_BUDGET):
        raise ValueError("invalid remaining budget")

def _programs(programs):
    if type(programs) is not tuple or not 1<=len(programs)<=MAX_PROGRAMS:
        raise ValueError("invalid program count")
    for p in programs:
        if type(p) is not Program or type(p.indices) is not tuple or len(p.indices) not in (2,3) or any(type(i) is not int or not 0<=i<MAX_OPERATORS for i in p.indices) or tuple(sorted(set(p.indices)))!=p.indices or not _mask(p.flip):
            raise ValueError("invalid program")
    if len({p.indices for p in programs})!=len(programs):
        raise ValueError("duplicate program")

def choose(programs,live,spent,remaining):
    """Original active _choose score; ties preserve declared order."""
    _state(live,spent,remaining)
    _programs(programs)
    if live.bit_count()<=1:return None
    clean=live^spent
    total,fresh=live.bit_count(),clean.bit_count()
    volume=total+remaining*fresh
    best,choice=None,None
    for program in programs:
        yes=live&program.flip
        if not yes or yes==live:continue
        n=yes.bit_count()
        branch=n+(remaining-2)*(yes&clean).bit_count()+fresh
        score=(abs(volume-2*branch),abs(total-2*n))
        if best is None or score<best:best,choice=score,program
    return choice

def narrow(live,spent,yes,same,robust=True):
    """Original narrow law, now checked; None is not a measurement."""
    _state(live,spent)
    if not _mask(yes) or type(same) is not bool or type(robust) is not bool:
        raise ValueError("invalid measurement")
    match=yes if same else ~yes
    if not robust:return live&match,0
    clean=live^spent
    spent=(spent&match)|(clean&~match)
    return (clean&match)|spent,spent
