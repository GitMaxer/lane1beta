"""Bounded training-only margin debt controller, equal physical lesson budget.

Uses actual previous teacher ONSET scores to allocate the next wave. No held
reads, no hard-coded new vs old classes, no inference intervention. At least
six, at most fourteen exposures per observed class, 50 total. Round-robin
within class prevents a single easy or difficult source from taking the quota.
"""
import collections,json,math
import numpy as np
from ..blue_wave18_ca3_source_gate.gate import require

def allocate(debts,budget=50,floor=6,ceiling=14):
    require(type(debts)is dict and len(debts)==5 and all(np.isfinite(v)and v>=0 for v in debts.values()),'five finite observed debts')
    require(floor*len(debts)<=budget<=ceiling*len(debts),'feasible quota')
    q={w:floor for w in sorted(debts)};weights={w:float(debts[w])+.05 for w in q}
    # Smooth bounded marginal utility; integer seat allocation is deterministic.
    while sum(q.values())<budget:
        w=max((w for w in q if q[w]<ceiling),key=lambda w:(weights[w]/(1+q[w]-floor),-q[w],w));q[w]+=1
    return q

def teacher_debt(trace,wave,token_to_word):
    data=collections.defaultdict(list);events=collections.Counter();last_group=None
    for line in trace.read_text().splitlines():
        r=json.loads(line)
        if r['kind']!='teacher' or r['wave']!=wave or not r['onset']:continue
        t=r['target'];w=token_to_word[t];events[w]+=1
        if not r['eventful']:
            data[w].append(1.0);continue
        s=r['score'];p=s['probe'];v=p[str(t)]['score'];rival=max(p[str(a)]['score']for a in token_to_word if a!=t)
        # Full-vocab margin against winner handles a non-observed competitor;
        # positive margin against taught classes is used only if actual winner.
        margin=float(v-rival)if s['winner']==t else float(p[str(t)]['margin']);data[w].append(min(3.,max(0.,.20-margin)))
    require(set(data)==set(token_to_word.values())and all(events[w]>=6 for w in data),'complete observed teacher cohort')
    return {w:float(np.mean(z))for w,z in data.items()},dict(events)

def schedule_for(training,quotas,rng):
    groups={w:[r for r in training if r['answer']==w]for w in quotas};require(all(groups.values()),'full observed source roster')
    items=[]
    for w,grp in groups.items():
        q=quotas[w];n=0
        while n<q:
            used=min(q-n,len(grp));items.extend(grp[i]for i in rng.permutation(len(grp))[:used]);n+=used
    require(dict(collections.Counter(r['answer']for r in items))==quotas,'same total teacher budget')
    return [items[i]for i in rng.permutation(len(items))]
