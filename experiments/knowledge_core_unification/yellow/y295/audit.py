"""Independent source, decoder, local update and held criterion verification."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.global_merge.native_memory_response import code
from ..y250.readout import target,metrics,LAMBDAS
from ..y276.bank import canonical
from .native import unpack,pack,ARMS,BASIS,CAL,QUERIES
from .credit_audit import proposed

def audit(d):
    assert d['assets']=={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    c=d['capture'];m=c['manifest'];seed=m['seed'];assert seed in (22101,22103,22107)
    w=world(seed+20000,28);body=w.body;a=Memory.acquire(body,('sense',),width=256,seed=seed);b=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512']
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist()
    groups=dict(basis=names[:12],cal=names[12:20],old=names[20:24],new=names[24:]);assert groups==m['groups'];truth=m['truth']
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');f=factual(body,_probe(key));x=a.recover(key);y=b.recover(key)
        assert x[0]==y[0]=='recovered' and f.evidence.status=='observed' and canonical(f.evidence.pins)==canonical(truth[s]['pins'])
        np.testing.assert_allclose(values(x[1]),values(y[1]),rtol=0.,atol=1e-8);np.testing.assert_allclose(values(x[1]),values(f.paired),rtol=0.,atol=1e-8)
        np.testing.assert_array_equal(target(x[1]),truth[s]['target']);np.testing.assert_allclose(code(x[1]),truth[s]['code'],rtol=0.,atol=1e-12)
    ob={};ticks=0;event_refused=0;coords=0
    def verify(r,bound):
        nonlocal ticks,event_refused
        s=r['source'];assert r['bound']==bound and canonical(r['pins'])==canonical(truth[s]['pins']) and s in r['cue']
        u=unpack(r['input']);z=unpack(r['raw']);assert u.shape==(64,) and z.shape==(4,128) and np.isfinite(u).all() and np.isfinite(z).all() and np.all((z>=0)&(z<=2))
        w=np.asarray(r['winners']);assert w.shape==(4,) and np.all((w>=0)&(w<=128))
        first=np.flatnonzero(w>0);first=int(first[0]) if len(first) else None;assert first==r['first']
        assert len(r['frames'])==4 and all(v['zonal']==n for v,n in zip(r['frames'],w))
        assert all(y['tick']==x['tick']+1 for x,y in zip(r['frames'],r['frames'][1:]))
        k=s,r['cue'],bound;v=(r['ids'],r['input']['sha256'])
        if k in ob:assert v==ob[k]
        else:ob[k]=v
        ticks+=4;event_refused+=int(first is None)
        return np.zeros(128,float) if first is None else z[first].astype(float)
    cal=c['calibration'];assert len(cal)==40
    for part,templates in (('basis',BASIS),('cal',CAL)):
        rr=[r for r in cal if r['split']==part];assert [(r['source'],r['cue']) for r in rr]==[(s,t.format(s)) for s in groups[part] for t in templates]
    xx={p:[] for p in ('basis','cal')};yy={p:[] for p in xx}
    for r in cal:xx[r['split']].append(verify(r,True));yy[r['split']].append(truth[r['source']]['target'])
    if c['status']=='calibration_event_refused':
        assert event_refused and ticks==160 and not c['arms'];return dict(seed=seed,status=c['status'],ticks=ticks,refused_events=event_refused,qualified=False)
    assert c['status']=='complete' and c['rollback_exact'] and c['physical_ticks']==1216
    x=np.array(xx['basis']);y=np.array(yy['basis']);cx=np.array(xx['cal']);cy=np.array(yy['cal'])
    mx=x.mean(0);my=y.mean(0);z=x-mx;scale=max(float(np.sqrt(np.mean(np.sum(z*z,axis=1)))),1e-12)
    U,s,V=np.linalg.svd(z/scale,full_matrices=False);best=[];Bs=[]
    for l in LAMBDAS:
        B=(V.T*(s/(s*s+l)))@(U.T@(y-my))/scale;Bs.append(B);best.append(float(np.mean(((cx-mx)@B+my-cy)**2)))
    i=min(range(len(best)),key=lambda i:(best[i],LAMBDAS[i]));B=Bs[i];bias=my-mx@B;q=c['decoder']
    np.testing.assert_allclose(best,q['grid'],rtol=1e-7,atol=1e-12);assert q['lam']==LAMBDAS[i]
    np.testing.assert_allclose(B,unpack(q['B']),rtol=1e-7,atol=1e-10);np.testing.assert_allclose(bias,unpack(q['b']),rtol=1e-7,atol=1e-10)
    # Use independently reproduced SVD decoder for scoring and expected teacher gradient.
    def score(rr):
        nonlocal coords
        order=[(s,j,t.format(s)) for s in groups['old']+groups['new'] for j,t in enumerate(QUERIES)]
        assert [(r['source'],r['query_index'],r['cue']) for r in rr]==order
        out={}
        for r in rr:
            f=verify(r,False);p=f@B+bias;np.testing.assert_allclose(p,r['prediction'],rtol=1e-7,atol=1e-10);coords+=len(p);assert r['update'] is None
            if r['query_index']==0:continue
            s=r['source'];out.setdefault(s,[]).append((truth[s]['target'],p))
        result={}
        for part in ('old','new'):
            v=[q for s in groups[part] for q in out[s]];ty,py=zip(*v);result[part]=metrics(np.asarray(ty),np.asarray(py))
            result[part]['per_source']={s:float(np.mean([(np.asarray(y)-p)**2 for y,p in out[s]])) for s in groups[part]}
        return result
    initial=score(c['initial']);stat={};max_delta=0.;update_checks=0;update_bitwise=0;updates=0;gate_events=0
    anatomy={k:unpack(m['anatomy'][k]) for k in ('zone','recurrent')};rate=m['anatomy']['learning_rate']
    for arm in ARMS:
        aw={k:unpack(v) for k,v in m['initial_weights'].items()};stat[arm]={}
        for part in ('old','new'):
            q=c['arms'][arm][part];rr=q['training'];assert len(rr)==16
            assert [r['source'] for r in rr]==groups[part]*4 and all(r['cue']==QUERIES[0].format(r['source']) for r in rr)
            local=0
            for r in rr:
                f=verify(r,False);u=r['update'];teacher=groups[part][(groups[part].index(r['source'])+1)%4] if arm=='shuffled' else r['source']
                if u is None:
                    assert arm=='no_update' or r['first'] is None or r['status'] in ('chemical_gate_closed','zero_credit')
                    continue
                assert arm!='no_update' and u['teacher']==teacher and r['first'] is not None
                frame=r['frames'][r['first']];assert frame['tick']==u['tick'] and frame['phase']=='awake' and frame['f_mod']>0
                expected=(np.asarray(truth[teacher]['target'])-(f@B+bias))@B.T;norm=float(np.linalg.norm(expected));np.testing.assert_allclose(norm,u['raw_credit_norm'],rtol=1e-7,atol=1e-10)
                credit=unpack(u['credit']);np.testing.assert_allclose(expected/norm,credit,atol=1e-7,rtol=1e-6);gate_events+=1
                for name,tr,declared in [('zone','zonal_trace','zonal_delta'),('recurrent','recurrent_trace','recurrent_delta')]:
                    before=aw[name];assert pack(before)['sha256']==u['before'][name];after=unpack(u['after_weights'][name]);assert pack(after)['sha256']==u['after'][name]
                    expr=proposed(before,unpack(u[tr]),anatomy[name],credit,rate,frame['f_mod'],frame['da'],1. if name=='zone' else frame['nmda'])
                    err=float(np.max(abs(expr-after)));max_delta=max(max_delta,err);np.testing.assert_allclose(expr,after,rtol=1e-6,atol=2e-7)
                    np.testing.assert_array_equal(after-before,unpack(u[declared]));assert np.array_equal(before>0,after>0);aw[name]=after;update_checks+=after.size;update_bitwise+=int(np.sum(expr.view("<u4")==after.view("<u4")))
                actual=float(np.sqrt(sum(float(np.sum(unpack(u[k])**2)) for k in ('zonal_delta','recurrent_delta'))));np.testing.assert_allclose(actual,u['delta'],rtol=1e-5,atol=2e-7)
                local+=int(u['delta']>0);updates+=int(u['delta']>0)
            for k,v in q['weights'].items():np.testing.assert_array_equal(aw[k],unpack(v))
            stat[arm][part]=dict(metrics=score(q['read']),actual_updates=local)
    assert ticks==1216
    def e(arm,phase,part):return stat[arm][phase]['metrics'][part]['mse']
    missing_held=sum(r['first'] is None for rr in [c['initial']]+[c['arms'][arm][p]['read'] for arm in ARMS for p in ('old','new')] for r in rr if r['query_index']>0)
    old=e('aligned','old','old');new=e('aligned','new','new');ret=e('aligned','new','old')
    gates=dict(physical=missing_held==0,old=old<initial['old']['mse'] and all(old<e(a,'old','old') for a in ('shuffled','no_update')),
               new=new<initial['new']['mse'] and all(new<e(a,'new','new') for a in ('shuffled','no_update')),
               retention=ret<=old+1e-8 and all(ret<=e(a,'new','old') for a in ('shuffled','no_update')))
    return dict(seed=seed,status='complete',ticks=ticks,qualified=all(gates.values()),gates=gates,initial=initial,arms=stat,prediction_coordinates=coords,update_coordinates=update_checks,update_bitwise=update_bitwise,max_update_delta=max_delta,physical_updates=updates,admitted_credit_events=gate_events,missing_held=missing_held,missing_all_events=event_refused)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[audit(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['qualified'],v.get('gates')) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
