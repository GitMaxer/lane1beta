"""Receipt-only two-context support geometry; never installs a native hook.

For one protected onset, the normalized bisector maximizes the minimum
fraction of each free optimum for the teacher and same-context natural
onset. Opposite or unavailable residuals fail closed. This is a geometric
candidate, not a prediction of output correctness or a learning update.
"""
from __future__ import annotations
import argparse,json,math,statistics
from pathlib import Path

def dot(a,b):
    if len(a)!=len(b):raise ValueError('geometry dimension')
    return math.fsum(x*y for x,y in zip(a,b))

def norm(a):return math.sqrt(dot(a,a))

def unit(a,eps=1e-12):
    n=norm(a)
    if not math.isfinite(n) or n<=eps:return None
    return [x/n for x in a]

def residual(v,u):
    p=dot(v,u)
    return [x-p*y for x,y in zip(v,u)]

def geometry(teacher,live_same,protected,eps=1e-6):
    if not (len(teacher)==len(live_same)==len(protected) and len(teacher)>0):
        raise ValueError('geometry dimension')
    if not all(math.isfinite(z)for v in (teacher,live_same,protected)for z in v):
        raise ValueError('nonfinite geometry')
    u=unit(protected)
    if u is None:return dict(admitted=False,reason='no protected direction')
    x,y=residual(teacher,u),residual(live_same,u)
    nx,ny=norm(x),norm(y);a,b=unit(x),unit(y)
    if a is None or b is None or nx<=eps*norm(teacher) or ny<=eps*norm(live_same):
        return dict(admitted=False,reason='zero protected residual')
    c=max(-1.,min(1.,dot(a,b)))
    base=dict(teacher_residual=nx,live_residual=ny,residual_cosine=c,projected_teacher_support=dot(teacher,a),projected_live_support=dot(live_same,a))
    d=unit([p+q for p,q in zip(a,b)],eps)
    if d is None:return dict(admitted=False,reason='opposite residuals',**base)
    t,l=dot(teacher,d),dot(live_same,d)
    f=math.sqrt(max(0.,(1+c)/2))
    if min(t,l)<=0 or abs(dot(protected,d))>1e-8*norm(protected) or abs(t/nx-f)>1e-8 or abs(l/ny-f)>1e-8:
        return dict(admitted=False,reason='numerical certificate failure',**base)
    return dict(admitted=True,balanced_teacher_support=t,balanced_live_support=l,
                fraction_of_each_ideal=f,protected_support=dot(protected,d),**base)

def report(receipt):
    if receipt['status']!='complete':raise ValueError('incomplete native receipt')
    rows=[]
    for arm,a in receipt['arms'].items():
        if arm!='phase_projected':continue
        for lesson in a['lessons']:
            for credit in lesson['credit']:
                v=credit.get('local')
                if not v or v['certificate']['phase']!='content':continue
                ctx=v['certificate']['source_context']
                same=[r for r in lesson['witnesses']if r['context']==ctx]
                other=[r for r in lesson['witnesses']if r['context']!=ctx]
                if len(same)!=1 or len(other)!=1:continue # no invented witness
                if any(r['owner']!=lesson['witness_owner']or not r['source_bound']for r in same+other):raise ValueError('foreign source')
                g=geometry(v['feature'],same[0]['feature'],other[0]['feature'])
                if g.get('projected_teacher_support') is not None and abs(g['projected_teacher_support']-v['certificate']['effective_norm'])>2e-6:raise ValueError('projected receipt mismatch')
                rows.append(dict(source=lesson['sid'],wave=lesson['wave'],same_source=same[0]['source'],protected_source=other[0]['source'],teacher_pre_margin=v['pre_margin'],teacher_post_margin=v['post_margin'],target_coefficient=v['certificate']['target_coeff'],**g))
    admitted=[r for r in rows if r['admitted']]
    return dict(seed=receipt['seed'],measurement='offline geometry from actual current TRAIN-source native receipt features; no weight or physics changes, no heldout features, no behavioral prediction',content_receipts=len(rows),admitted=len(admitted),
                nonpositive_original_live=sum(r.get('projected_live_support',1)<=0 for r in rows),
                positive_balanced_live=sum(r['balanced_live_support']>0 for r in admitted),
                median_original_live=statistics.median(r['projected_live_support']for r in admitted)if admitted else None,
                median_balanced_live=statistics.median(r['balanced_live_support']for r in admitted)if admitted else None,
                median_teacher_fraction=statistics.median(r['fraction_of_each_ideal']for r in admitted)if admitted else None,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipts',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.write_text(json.dumps([report(json.loads(p.read_text()))for p in a.receipts],indent=2)+'\n')
