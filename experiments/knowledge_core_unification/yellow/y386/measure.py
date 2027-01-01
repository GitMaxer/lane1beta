"""Actual emitted-cell-only analog payload probe, detached, no new Mesh event."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y382.audit import validate_rows
from ..y350.relation import centered,drive
def unit(x):
    x=np.asarray(x,float).reshape(-1);n=np.linalg.norm(x)
    return x/n if n>1e-12 else None
def payload(z,reference=None):
    b=unpack(z['lanes']['basal']).astype(float);sp=unpack(z['lanes']['spikes'])>0
    assert b.shape==sp.shape==(2,128) and np.isfinite(b).all()
    # Gate entire tick on actual current-source Mesh receipt; this does NOT
    # assert every fired cell was a final Mesh winning edge.
    if z['current_events']<=0:sp=np.zeros_like(sp)
    only=np.zeros_like(b);absolute=np.where(sp,b,0.)
    for i in range(2):
        if sp[i].any():only[i,sp[i]]=b[i,sp[i]]-np.mean(b[i,sp[i]])
    ref=np.zeros_like(b) if reference is None else np.where(sp,b-reference,0.)
    for x in (only,absolute,ref):assert np.all(x[~sp]==0)
    return dict(binary=sp.astype(float),fired_center=only,fired_absolute=absolute,fired_reference=ref)
def vector(r,reference,kind,temporal):
    rows=r['rows'];xs=[payload(z,reference)[kind] for z in rows]
    if temporal=='first':return None if r['first'] is None else unit(xs[r['first']])
    if temporal=='sum':return unit(np.sum(xs,axis=0))
    if temporal=='concat':return unit(np.stack(xs))
    raise ValueError('mode')
def classify(x,protos):
    if x is None:return None
    d=sorted(((float(x@v),s) for s,v in protos.items() if v is not None),reverse=True)
    return d[0][1] if len(d)>1 and d[0][0]-d[1][0]>1e-12 else None
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);m=d['capture']['manifest'];a=d['capture']['arms']['factor'];train=a['trainA'];held=[r for r in a['read'] if r['context']=='A']
    assert len(held)==32 and len(train)==32
    # Historical reference learned without held queries, separately per
    # cell; no target or source labels used for reference.
    ref=np.mean([unpack(z['lanes']['basal']).astype(float) for r in train for z in r['rows']],axis=0)
    results={}
    for k in ('binary','fired_center','fired_absolute','fired_reference'):
        for t in ('first','sum','concat'):
            reps={s:[] for s in m['subjects']}
            for r in train:
                validate_rows(r);v=vector(r,ref,k,t)
                if v is not None:reps[r['source']].append(v)
            ps={s:unit(np.mean(v,axis=0)) if v else None for s,v in reps.items()}
            for ss in ('initial_unshifted','trained_calibrated'):
                for mode in ('stock','keyed','shuffled','zero'):
                    rs=[r for r in held if r['snapshot']==ss and r['mode']==mode];assert len(rs)==4
                    v=[(r,vector(r,ref,k,t)) for r in rs]
                    q=dict(attempts=4,valid=sum(x is not None for r,x in v),correct=sum(classify(x,ps)==r['source'] for r,x in v),wrong_drive_correct=sum(r['drive_source'] is not None and r['drive_source']!=r['source'] and classify(x,ps)==r['drive_source'] for r,x in v))
                    results[f'{k}/{t}/{ss}/{mode}']=q
    # Address-support check separate from learned historical prototypes.
    # Known codebook, no factual target or held tuning; count route identity
    # only if packet actually contains fired-cell amplitude.
    supports={}
    for ctx in ('A','D','E'):
        supports[ctx]={}
        for s in m['subjects']:
            z=np.zeros((2,128))
            for i in range(2):z[i,drive(m['seed'],'factor',s,ctx,i)]=1
            supports[ctx][s]=unit(z)
    tagged={}
    for kind in ('binary','fired_center','fired_absolute','fired_reference'):
        for time in ('first','sum'):
            for ss in ('initial_unshifted','trained_calibrated'):
                for mode in ('stock','keyed','shuffled','zero'):
                    rs=[r for r in a['read'] if r['snapshot']==ss and r['mode']==mode];assert len(rs)==12
                    pred=[(r,classify(vector(r,ref,kind,time),supports[r['context']])) for r in rs]
                    tagged[f'{kind}/{time}/{ss}/{mode}']=dict(attempts=12,requested=sum(b==r['source'] for r,b in pred),delivered=sum(r['drive_source'] is not None and b==r['drive_source'] for r,b in pred))
    return dict(seed=m['seed'],raw_sha256=sha,new_physical_ticks=0,source='Y382 actual fired-cell payload probe',results=results,address_support=tagged)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
