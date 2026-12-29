"""Fixed context interleave using observed source keys only."""
def interleave(queries,wave):
    if type(wave)is not int or not 1<=wave<=3:raise ValueError("fixed wave")
    train=[q for q in queries if q.split=="train"]
    contexts=tuple(dict.fromkeys(q.context.literal for q in train))
    if len(train)!=24 or len(contexts)!=2:raise ValueError("fixed observed contextual inventory")
    groups=[[q for q in train if q.context.literal==c]for c in contexts]
    if any(len(g)!=12 for g in groups):raise ValueError("balanced actual contextual sources")
    off=(5*wave)%12
    a,b=[g[off:]+g[:off]for g in groups]
    if wave%2==0:a,b=b,a
    out=tuple(z for p in zip(a,b)for z in p)
    if len({q.source_id for q in out})!=24 or {q.source_id for q in out}!={q.source_id for q in train}:raise ValueError("complete source permutation")
    if any(x.context.literal==y.context.literal for x,y in zip(out,out[1:])):raise ValueError("unbalanced context adjacency")
    return out
