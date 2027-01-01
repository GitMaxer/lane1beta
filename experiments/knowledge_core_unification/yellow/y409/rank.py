"""Finite-source lower order statistic; no assumption of native exchangeability.
Group repetitions are not independent calibration samples.
"""
from __future__ import annotations
from fractions import Fraction

def rank_limit(groups,alpha):
    if type(groups) is not dict or not groups:raise ValueError('nonempty distinct source groups')
    a=Fraction(alpha)
    if not 0<a<1:raise ValueError('alpha')
    values=[];repetitions=None
    for k,v in groups.items():
        if type(k) is not str or not k or type(v) not in (list,tuple) or not v or any(type(x) is not int or x<0 for x in v):raise ValueError('typed group counts')
        if repetitions is None:repetitions=len(v)
        if len(v)!=repetitions:raise ValueError('unequal group observation protocol')
        values.append(min(v))
    n=len(values);j=min(n,((n+1)*a.numerator)//a.denominator)
    return dict(total=0 if j==0 else sorted(values)[j-1],source_groups=n,wordings_per_group=repetitions,order=j,conditional_rank_bound=f'{j}/{n+1}',deterministic_nonnegative_only=j==0,authority=False,condition='exchangeable group minima with identical measurement protocol; not established for new biological wording or source')

def exact_leave_one_out(values,j):
    """For a fixed (n+1)-vector, count strict lower-tail breaches over all designated held sources."""
    if type(j) is not int or not 1<=j<len(values):raise ValueError('order')
    return sum(v<sorted(values[:i]+values[i+1:])[j-1] for i,v in enumerate(values))
