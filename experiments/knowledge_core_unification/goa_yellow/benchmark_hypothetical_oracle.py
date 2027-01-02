"""Independent finite literal proposal-overlay oracle for detached tests."""
from collections import defaultdict
from itertools import combinations
from .benchmark_recursive_reasoning import S

def literal_oracle(w,q,laws,target,chosen):
    """Test-only raw exhaustive finite actual+caller proposal overlay."""
    by=defaultdict(list);add=defaultdict(set)
    for l in laws:by[l.head].append(l)
    for p in chosen:add[p.subject,p.predicate].add(p.object)
    def slot(a,p):
        vals={r.obj for r in w.lookup(S,a,p)}|add.get((a,p),set())
        if w.schema[p].functional and len(vals)>1:raise ValueError('conflict')
        return vals
    try:
        # selected proposal slots, even if not reached, cannot introduce
        # ambiguity in a functional actual slot.
        for a,p in add:
            if w.schema[p].functional:slot(a,p)
        todo=[(q.subject,q.predicate)];states=set();values=set()
        while todo:
            a,p=todo.pop()
            if (a,p) in states:continue
            states.add((a,p));values|=slot(a,p)
            for l in by[p]:
                if l.guard and l.guard[1] not in slot(a,l.guard[0]):continue
                tail=l.path[-1] if l.path[-1] in by else None
                path=l.path[:-1] if tail else l.path
                # literal path enumeration, finite <=4 path positions
                front=[a]
                for pred in path:
                    front=[v for u in front for v in slot(u,pred)]
                if tail:todo.extend((v,tail) for v in front)
                else:values.update(front)
        return target in values
    except ValueError:return False

def exhaustive_oracle(w,q,laws,target,ps):
    good=[]
    for n in range(1,len(ps)+1):
        for ix in combinations(range(len(ps)),n):
            if literal_oracle(w,q,laws,target,[ps[i] for i in ix]):good.append(frozenset(ps[i].id for i in ix))
    return {x for x in good if not any(y<x for y in good)}
