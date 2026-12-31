"""Kernel M diagnostics from already audited actual Y323 physical event records."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y323.operator import unit_feature
from ..y323.audit import evaluate as audit_native
from ..y250.readout import metrics
from .kernel import kernel,solve,protected
def run(doc):
    primary=audit_native(doc);c=doc['capture'];truth=c['truth'];groups=c['groups'];results={}
    def samples(rows,training=False):
        result=[]
        for r in rows:
            if r['first'] is None:continue
            u=unit_feature(unpack(r['rows'][r['first']]['afferent']))
            if u is None:continue
            if training:assert r['writes']['afferent_local']['applied']
            s=r['source'];result.append((u,np.asarray(truth[s]['target']),s))
        return result
    old=samples(c['phases']['old']['training'],True);new=samples(c['phases']['new']['training'],True)
    A,Y=np.stack([r[0] for r in old]),np.stack([r[1] for r in old]);B,Z=np.stack([r[0] for r in new]),np.stack([r[1] for r in new])
    read={k:samples(c['phases'][k]['read']) for k in ('old','new')}
    def score(f,phase):
        out={}
        for k in groups:
            samples0=[v for v in read[phase] if v[2] in groups[k]]
            if not samples0:out[k]=dict(count=0,mse=None);continue
            x,y=np.stack([v[0] for v in samples0]),np.stack([v[1] for v in samples0]);out[k]=dict(count=len(x),**metrics(y,f(x)))
        return out
    for kind in ('linear','angular'):
        aa=solve(A,Y,kind);combined=np.vstack([A,B]);target=np.vstack([Y,Z]);ab=solve(combined,target,kind)
        f,drift,rank,size=protected(A,Y,B,Z,kind)
        a=score(lambda x:kernel(x,A,kind)@aa,'old');b=score(lambda x:kernel(x,combined,kind)@ab,'new');p=score(f,'new')
        base=primary['scores']['new']['afferent_protect']
        cond=p['old']['mse']<base['old']['mse'] and p['new']['mse']<base['new']['mse'] and p['old']['mse']<=a['old']['mse']+.01 and p['old']['mse']<b['old']['mse'] and p['new']['mse']<=1.05*b['new']['mse']
        results[kind]=dict(initial=a,unprotected=b,protected=p,old_training_drift=drift,old_rank=rank,stored_float_coords=size,conditional=cond,qualified=cond and primary['physical_missing']==0)
    return dict(seed=c['seed'],scope='historical physical feature kernel M diagnostic; no new native event/learning',actual_physical_ticks_added=0,primary_physical_missing=primary['physical_missing'],old_admitted=len(old),new_admitted=len(new),original=primary['scores']['new']['afferent_protect'],nearest=primary['scores']['new']['nearest'],results=results)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],[(k,z['conditional'],z['qualified'],z['protected']['old']['mse'],z['protected']['new']['mse']) for k,z in v['results'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
