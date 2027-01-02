"""Independent raw finite actual/proposal overlay incompatibility oracle."""
from collections import defaultdict
from itertools import combinations
from .benchmark_recursive_reasoning import S

def strict_conflict(w,q,laws,chosen):
    by=defaultdict(list);add=defaultdict(set)
    for l in laws:by[l.head].append(l)
    for p in chosen:add[p.subject,p.predicate].add(p.object)
    def slot(a,p):
        vals={f.obj for f in w.lookup(S,a,p)}|add.get((a,p),set())
        if w.schema[p].functional and len(vals)>1:raise ValueError('conflict')
        return vals
    try:
        # All explicitly selected functional proposal slots, even if not
        # reached by query, must be locally compatible.
        for a,p in add:
            if w.schema[p].functional:slot(a,p)
        todo=[(q.subject,q.predicate)];seen=set()
        while todo:
            a,p=todo.pop()
            if (a,p) in seen:continue
            seen.add((a,p));slot(a,p)
            for l in by[p]:
                if l.guard and l.guard[1] not in slot(a,l.guard[0]):continue
                tail=l.path[-1] if l.path[-1] in by else None
                path=l.path[:-1] if tail else l.path
                front=[a]
                for pred in path:front=[v for u in front for v in slot(u,pred)]
                if tail:todo.extend((v,tail) for v in front)
        return False
    except ValueError:return True

def brute_minimal_conflicts(w,q,laws,ps):
    family=[]
    for n in range(len(ps)+1):
        for ix in combinations(range(len(ps)),n):
            if strict_conflict(w,q,laws,[ps[i] for i in ix]):family.append(frozenset(ps[i].id for i in ix))
    return {f for f in family if not any(z<f for z in family)}
