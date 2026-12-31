"""Variable-event clocked physical forcing prediction from observed reference and known sensory input."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y287.receipts import paired
from ..y292.envelope import recurrent
ANCHORS=np.array([.35,.55,.75]);LAMBDAS=(.01,.1,1.,10.)
MODES=('forcing','forcing_sham','mean_forcing','recurrence_only','persistence','direct_state','direct_input')

def collect(d):
    _,checks=paired(d);c=d['capture'];rec=c['recurrent'];targets=np.asarray(rec['targets']);weights=decode(rec['weights']);base=rec['base_retention'];initial=decode(rec['initial'])
    rows=[]
    for r in c['rows']:
        a=decode(r['raw']).astype(float);src=np.array([v['source_map'] for v in r['physiology']]);envelope=np.where(src>=0,a,0.);ach=np.array([.5 if v['chemistry'] is None else float(v['chemistry']['global_state'].get('ach',.5)) for v in r['physiology']])
        u=decode(r['inputs']).astype(float)[1];cue=decode(r['cue_vector']).astype(float)
        # Timestamp 4 is the last observed reference; future state and chemistry hidden from models.
        rows.append(dict(split=r['split'],source=r['source'],gain=r['gains'][1],sign=r['sign'],input=u,reference=a[3],cue=cue,ach=float(ach[3]),
                          future=a[4:],forcing=envelope[4:],future_ach=ach[4:],events=(src[4:]>=0).any(1)))
    return rows,(targets,weights,base),checks

def blocks(row,mode):
    return [row['input']] if mode=='direct_input' else [row['input'],row['reference'],row['cue']]

class Model:
    def __init__(self,rows,anatomy,mode,l,svd=False):
        self.anatomy=anatomy;self.mode=mode;self.params=[];self.svd=svd
        if mode in ('recurrence_only','persistence'):return
        for g in ANCHORS:
            rr=[r for r in rows if r['gain']==g];assert len(rr)==24
            by=list(zip(*(blocks(r,mode) for r in rr),strict=True));raw=[np.stack(v) for v in by];mu=[x.mean(0) for x in raw];scale=[max(float(np.sqrt(np.mean(np.sum((x-a)**2,axis=1)))),1e-12) for x,a in zip(raw,mu)]
            X=np.column_stack([(x-a)/s for x,a,s in zip(raw,mu,scale)])/np.sqrt(len(raw))
            vals=[r['forcing'].ravel() if mode.startswith('forcing') or mode=='mean_forcing' else r['future'].ravel() for r in rr]
            Y=np.column_stack([np.stack(vals),np.stack([r['events'] for r in rr]).astype(float)])
            if mode=='forcing_sham':Y=np.roll(Y,6,axis=0)
            my=Y.mean(0);Z=Y-my
            if svd:
                if mode=='mean_forcing':alpha=np.zeros((X.shape[1],Z.shape[1]))
                else:
                    U,s,V=np.linalg.svd(X,full_matrices=False);alpha=(V.T*(s/(s*s+l)))@(U.T@Z)
            else:alpha=np.zeros_like(Z) if mode=='mean_forcing' else np.linalg.solve(X@X.T+l*np.eye(len(X)),Z)
            self.params.append((mu,scale,X,my,alpha))
    def predict(self,r):
        target,weights,base=self.anatomy;g=r['gain']
        if self.mode not in ('recurrence_only','persistence'):
            i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));w=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i]);assert 0<=w<=1
            def at(k):
                mu,s,X,my,alpha=self.params[k];x=np.concatenate([(v-a)/q for v,a,q in zip(blocks(r,self.mode),mu,s)])/np.sqrt(len(mu));return (x@alpha if self.svd else (x@X.T)@alpha)+my
            y=(1-w)*at(i)+w*at(i+1);v=np.clip(y[:24*128].reshape(24,128),0.,2.);event=y[-24:]>=.5
            if self.mode.startswith('direct'):return v,event
            forcing=v*event[:,None]
        elif self.mode=='persistence':return np.broadcast_to(r['reference'],(24,128)),np.zeros(24,bool)
        else:forcing=np.zeros((24,128),float)
        return rollout(r,forcing,np.full(24,r['ach']),self.anatomy)

def rollout(r,forcing,ach,anatomy):
    targets,weights,base=anatomy;p=r['reference'].astype('<f4');out=[];events=[]
    for v,h in zip(forcing,ach,strict=True):
        q=recurrent(p,targets,weights,base,float(h));a=np.asarray(v,dtype='<f4');events.append(bool(np.any((a>0)&(a>=q))));p=np.clip(np.maximum(q,a),0.,2.);out.append(p.copy())
    return np.stack(out),np.array(events)

def score(rows,predict):
    raw=[];pairs={};tp=fp=fn=exact=0;nt=0
    for r in rows:
        y,e=predict(r);assert y.shape==(24,128) and e.shape==(24,) and np.isfinite(y).all()
        raw.append(float(np.mean((y-r['future'])**2)));a=r['events'];tp+=int(np.sum(a&e));fp+=int(np.sum(~a&e));fn+=int(np.sum(a&~e));exact+=int(np.array_equal(a,e));nt+=len(a)
        pairs.setdefault((r['source'],r['gain']),{})[r['sign']]=(y.astype(float),r['future'])
    odd=[]
    for p in pairs.values():
        u,v=p[-1];a,b=p[1];odd.append(float(np.mean(((a-u)-(b-v))**2)/4))
    return dict(raw_mse=float(np.mean(raw)),odd_mse=float(np.mean(odd)),event_f1=2*tp/max(2*tp+fp+fn,1),event_exact_rows=exact,event_tp=tp,event_fp=fp,event_fn=fn,ticks=nt)

def evaluate(d):
    rows,anatomy,checks=collect(d);by={p:[r for r in rows if r['split']==p] for p in ('fit','val','gaincal','held')}
    assert list(map(len,by.values()))==[72,48,16,16]
    out={};audit_coords=0;audit_max=0.
    for mode in MODES:
        models=[Model(by['fit'],anatomy,mode,l) for l in LAMBDAS];val=[score(by['val'],m.predict) for m in models]
        i=min(range(len(val)),key=lambda i:(val[i]['raw_mse']+val[i]['odd_mse'],LAMBDAS[i]));m=models[i]
        out[mode]=dict(ridge=LAMBDAS[i],val_grid=val,**{p:score(by[p],m.predict) for p in ('gaincal','held')})
        other=Model(by['fit'],anatomy,mode,LAMBDAS[i],svd=True)
        for part in ('gaincal','held'):
            for row in by[part]:
                a,b=m.predict(row);aa,bb=other.predict(row);np.testing.assert_allclose(a,aa,atol=2e-6,rtol=1e-6);np.testing.assert_array_equal(b,bb);audit_coords+=a.size;audit_max=max(audit_max,float(np.max(abs(a-aa))))
    oracle={}
    for mode in ('observed_forcing_actual_ach','observed_forcing_fixed_ach'):
        oracle[mode]={p:score(by[p],lambda r:rollout(r,r['forcing'],r['future_ach'] if mode.endswith('actual_ach') else np.full(24,r['ach']),anatomy)) for p in ('gaincal','held')}
    gate=all(out['forcing'][p][k]<v[p][k] for m,v in out.items() if m!='forcing' for p in ('gaincal','held') for k in ('raw_mse','odd_mse')) and all(out['forcing'][p]['event_f1']>=out['mean_forcing'][p]['event_f1'] for p in ('gaincal','held'))
    return dict(seed=d['capture']['seed'],checks=checks,models=out,observed_oracles=oracle,strict_gate=gate,independent_svd_coordinates=audit_coords,max_svd_delta=audit_max)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],r['strict_gate'],{k:[(v[p]['raw_mse'],v[p]['odd_mse'],v[p]['event_f1']) for p in ('gaincal','held')] for k,v in r['models'].items()},r['observed_oracles'])
if __name__=='__main__':main()
