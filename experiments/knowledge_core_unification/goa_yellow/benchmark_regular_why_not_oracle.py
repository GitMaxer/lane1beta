"""Independent raw actual Map oracle for scoped right-regular why-not."""
from collections import defaultdict,deque
from .benchmark_recursive_reasoning import S

def raw_oracle(w,q,laws,scope=S):
    """Literal raw Map.lookup product-state traversal, no GOA proof/frontier."""
    by=defaultdict(list)
    for l in laws:by[l.head].append(l)
    heads=set(by);seen=set();todo=deque([(q.subject,q.predicate)]);questions=set();inactive={};outputs=set()
    def vals(a,p):
        fs=w.lookup(scope,a,p);objects={f.obj for f in fs}
        if w.schema[p].functional and len(objects)>1:raise ValueError('conflict')
        return objects
    while todo:
        a,p=todo.popleft()
        if (a,p) in seen:continue
        seen.add((a,p))
        facts=vals(a,p);outputs.update(facts)
        if not facts:questions.add((a,p,a,p,'accepting_seed','',-1,''))
        for l in by[p]:
            if l.guard:
                gp,gv=l.guard;g=vals(a,gp)
                if not g:questions.add((a,gp,a,p,'missing_guard',l.key,-1,gv));continue
                if gv not in g:
                    value,=g;inactive[a,p,l.key]=(gv,value,tuple(f.key for f in w.lookup(scope,a,gp)));continue
            tail=l.path[-1] if l.path[-1] in heads else None;path=l.path[:-1] if tail else l.path
            # Exhaust literal path endpoints (not source-group combinations).
            front=[a]
            for i,step in enumerate(path):
                nxt=[]
                for u in front:
                    xs=vals(u,step)
                    if not xs:questions.add((u,step,a,p,'extensional_prefix',l.key,i,''))
                    nxt.extend(xs)
                front=nxt
                if not front:break
            if tail:todo.extend((u,tail) for u in front)
            else:outputs.update(front)
    return questions,inactive,outputs,seen

def actual_causes(r):
    return {(q.subject,q.predicate,c.state.subject,c.state.predicate,c.kind,c.law or '',c.position,c.required_guard_value or '') for q in r.questions for c in q.causes}

def actual_inactive(r):
    return {(x.state.subject,x.state.predicate,x.law):(x.required_guard_value,x.actual.object,tuple(y.id for y in x.actual.receipts)) for x in r.inactive_guards}
