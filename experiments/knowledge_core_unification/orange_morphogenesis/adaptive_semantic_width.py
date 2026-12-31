"""M373 provisional semantic ranking at nested observed field widths.
Confidence proxy requires both half-block rankings agree with full-prefix
winner and worst gap >= CAL threshold. Expands on disagreement, not a
guarantee of exact higher-width ranking or observed relation assertion.
"""
import numpy as np
def scores(q,C):
    q=np.asarray(q,float);C=np.asarray(C,float)
    if q.ndim!=1 or C.ndim!=2 or C.shape[1]!=len(q) or len(C)<2 or not np.isfinite(q).all() or not np.isfinite(C).all():raise ValueError('finite candidate fields')
    norm=np.linalg.norm(C,axis=1)*np.linalg.norm(q);s=C@q/np.maximum(norm,1e-12);s[norm<=1e-12]=-np.inf
    return s
def winner(s):
    if len(s)<2 or not np.isfinite(s).any():return None,0.
    top=np.argsort(-s,kind='stable')[:2];gap=float(s[top[0]]-s[top[1]]) if np.isfinite(s[top[1]]) else 0.
    return (int(top[0]),gap) if gap>0 else (None,0.)
def stability(q,C):
    w=len(q)
    if w<2 or w%2:raise ValueError('even nested semantic prefix')
    a,g=winner(scores(q,C));b,h=winner(scores(q[:w//2],C[:,:w//2]));c,i=winner(scores(q[w//2:],C[:,w//2:]))
    return dict(winner=a,stable=a is not None and a==b==c,gap=min(g,h,i) if a is not None and a==b==c else 0.)
def fit_thresholds(cal,widths,*,min_accept=5,min_accuracy=.95):
    if type(widths)is not tuple or tuple(sorted(set(widths)))!=widths or len(widths)<2 or not cal:raise ValueError('bounded ordered CAL widths')
    remaining=list(cal);thresholds={}
    for w in widths[:-1]:
        gaps=sorted({r['scores'][w]['gap'] for r in remaining if r['scores'][w]['stable']});choices=[]
        for t in gaps:
            x=[r for r in remaining if r['scores'][w]['stable'] and r['scores'][w]['gap']>=t];n=len(x);correct=sum(r['scores'][w]['winner']==r['reference'] for r in x)
            if n>=min_accept and correct/n>=min_accuracy:choices.append((n,correct,t))
        if not choices:thresholds[w]=None;continue
        n,correct,t=max(choices,key=lambda z:(z[0],z[1],z[2]));thresholds[w]=t;remaining=[r for r in remaining if not(r['scores'][w]['stable'] and r['scores'][w]['gap']>=t)]
    return thresholds
def select_width(records,widths,thresholds):
    for w in widths[:-1]:
        t=thresholds[w];s=records[w]
        if t is not None and s['stable'] and s['gap']>=t:return w,s['winner']
    return widths[-1],records[widths[-1]]['winner']
