"""Conservative source-template induction audit from observed writer role annotations.
No fixed verb dictionary, no target IDs, no learned production grammar claim.
Extract only exact unique name occurrences at word boundaries; lexical skeletons
are diagnostic until two independent unordered filler sets agree on relation and roles.
"""
import collections,hashlib,json,re
from pathlib import Path

def template(source,frame):
    relation,a,p=frame
    if a==p:return None
    loc=[]
    for role,word in (('agent',a),('patient',p)):
        m=list(re.finditer(r'(?<![\w-])'+re.escape(word)+r'(?![\w-])',source))
        if len(m)!=1:return None
        loc.append((m[0].start(),m[0].end(),role))
    loc.sort();(a0,a1,x),(b0,b1,y)=loc
    if a1>b0:return None
    return (source[:a0],source[a1:b0],source[b1:]),(relation,x,y),tuple(sorted(frame[1:]))

def induce(rows,min_pairs=2):
    # A row's independent synthetic writer role declaration is verified elsewhere against its source and actual prior receipts.
    # Do not train on decoder output, owner labels for responses or query test-set annotations.
    g=collections.defaultdict(list)
    for o in rows:
        f=template(o['source'],o['declared_frame'])
        if f:g[f[0]].append((f[1],f[2],o['source']))
    r=[]
    for k,data in sorted(g.items()):
        mappings={m for m,p,s in data};pairs={p for m,p,s in data};texts={s for m,p,s in data}
        status='conflicting_observed_role_assignment' if len(mappings)>1 else 'insufficient_independent_filler_sets' if len(pairs)<min_pairs else 'supported_restricted_template'
        r.append(dict(skeleton=list(k),status=status,mappings=sorted(mappings),independent_filler_sets=len(pairs),observations=len(data),distinct_literals=len(texts)))
    return r

def query(text,templates):
    out=[]
    for t in templates:
        if t['status']!='supported_restricted_template':continue
        a,b,c=t['skeleton'];m=re.fullmatch(re.escape(a)+r'([^\W\d_]+(?:-[^\W\d_]+)*)'+re.escape(b)+r'([^\W\d_]+(?:-[^\W\d_]+)*)'+re.escape(c),text,re.UNICODE)
        if m is None or m[1]==m[2]:continue
        rel,x,y=t['mappings'][0];by={x:m[1],y:m[2]};out.append((rel,by['agent'],by['patient']))
    unique=set(out);return next(iter(unique)) if len(unique)==1 else None

def audit(r):
    rows=r['owners'];ts=induce(rows);held=[]
    # Hold out the entire unordered filler pair, not a row with same names reversed.
    for row in rows:
        pair=tuple(sorted(row['declared_frame'][1:]));train=[o for o in rows if tuple(sorted(o['declared_frame'][1:]))!=pair];pred=query(row['source'],induce(train))
        held.append(dict(source=row['source'],declared=row['declared_frame'],predicted=pred,correct=pred==tuple(row['declared_frame']),deferred=pred is None))
    return dict(templates=ts,heldout=held,template_status=dict(collections.Counter(t['status'] for t in ts)),heldout_correct=sum(x['correct'] for x in held),heldout_deferred=sum(x['deferred'] for x in held),heldout_wrong=sum(not x['correct'] and not x['deferred'] for x in held))

if __name__=='__main__':
    import sys
    d=Path(sys.argv[1]);out={}
    for f in ('role_193.json','role_194.json','history_193.json','history_180_public.json'):
        z=json.loads((d/f).read_text());out[f]=audit(z['result'])
    (d/'template_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    for name,r in out.items():print(name,r['template_status'],r['heldout_correct'],r['heldout_deferred'],r['heldout_wrong'])
