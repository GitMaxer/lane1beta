"""Independent increased-load minimax role code allocation and native M audit."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y295.native import unpack,pack,QUERIES
from ..y313.audit import independent_address,mix
from ..y327.audit import independent_selected
from ..y250.readout import target,metrics
from .native import SEEDS,ARMS,OPS,TRAIN,HELD,LANES,lane,width

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed']
    assert seed in SEEDS and c['physical_ticks']==3600 and c['calibration_ticks']==16 and c['rollback_exact'] and c['no_native_training'] and m['protocol']=='Y345-v1' and m['only_theta']
    w=world(seed+20000,36);body=w.body;a=Memory.acquire(body,('sense',),width=256,seed=seed);b=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512']
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();anchors=names[:4];subjects=names[4:];groups=dict(old=subjects[:16],new=subjects[16:])
    assert anchors==m['anchors'] and subjects==m['subjects'] and groups==m['groups'];truth=m['truth'];labels={}
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(a,key);assert (p,pins)==qualified(b,key)
        assert tuple(truth[s]['key'])==key and truth[s]['proof']==p and canonical(pins)==canonical(truth[s]['pins'])
        labels[s]=target(factual(body,_probe(key)).paired);np.testing.assert_array_equal(labels[s],truth[s]['target']);np.testing.assert_array_equal(independent_address(key,None),truth[s]['address'])
    book={};overlap={}
    for arm in ARMS:
        history=[];usage=np.zeros((2,128),dtype=int);book[arm]={}
        for s in subjects:
            opts=[]
            for salt in ((None,) if arm=='static' else range(16)):
                z=np.zeros((2,128),dtype=bool)
                for cid in range(2):z[cid,independent_selected(truth[s]['key'],cid,salt)]=True
                mx=max((int(np.count_nonzero(z&v)) for v in history),default=0);load=int(2*usage[z].sum()+16)
                opts.append(((mx,load,salt if salt is not None else -1),z))
            _,z=min(opts,key=lambda x:x[0]);history.append(z);usage+=z;book[arm][s]=[np.flatnonzero(z[cid]).tolist() for cid in range(2)]
        overlap[arm]=max(int(np.count_nonzero(x&y)) for i,x in enumerate(history) for y in history[:i])
        assert book[arm]==m['codebooks'][arm]
    obs={};ticks=checks=writes=coords=0
    def validate(r,s,t,arm,chosen,clock,cal=False):
        nonlocal ticks,checks
        assert r['source']==s and r['address_source']==chosen and r['cue']==t.format(s)
        assert canonical(r['pins'])==canonical(truth[s]['pins']) and canonical(r['address_pins'])==canonical(truth[chosen]['pins'])
        if not cal:assert r['proof']==truth[s]['proof']
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);expected=mix(cue,independent_address(truth[s]['key'],None))
        np.testing.assert_allclose(x,expected.astype('<f4').astype(float),atol=2e-6,rtol=0.);checks+=64
        k=(s,t);v=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
        if k in obs:assert obs[k]==v
        else:obs[k]=v
        drive=None if cal else book[arm][chosen]
        assert r['drive']==drive
        first=None;features=dict.fromkeys(LANES);frames=r['rows'];assert len(frames)==(4 if cal else 8)
        for i,z in enumerate(frames):
            assert z['tick']==clock+1+i
            raw=unpack(z['raw']);aff=unpack(z['afferent']);q=unpack(z['sources'])
            assert raw.shape==aff.shape==q.shape==(128,) and np.all((q>=-2)&(q<=1))
            assert np.count_nonzero(q>=0)==z['current_events'] and np.array_equal(q==-1,raw==0)
            for v1 in z['lanes'].values():assert unpack(v1).shape==(2,128) and np.isfinite(unpack(v1)).all()
            if z['current_events'] and first is None:
                first=i
                basal=unpack(z['lanes']['basal']).astype(float);spikes=unpack(z['lanes']['spikes']).astype(float)
                for l,f in (('mesh',raw),('afferent',aff),('basal',basal-basal.mean(axis=1,keepdims=True)),('basalraw',basal),('spikes',spikes-spikes.mean(axis=1,keepdims=True))):
                    g=f.astype(float).reshape(-1);n=np.linalg.norm(g);features[l]=g/n if n>1e-12 else None
        assert first==r['first'];ticks+=len(frames)
        return features
    gaps=[[],[]];basals=[[],[]]
    assert len(m['cal'])==4
    for s,r in zip(anchors,m['cal'],strict=True):
        validate(r,s,QUERIES[0],'off',s,m['clock'][1],True);assert r['first'] is not None
        z=r['rows'][r['first']];v=unpack(z['lanes']['voltage']);th=unpack(z['lanes']['threshold']);refr=unpack(z['lanes']['refractory'])
        for cid in z['active']:
            gaps[cid].extend((v[cid]-th[cid])[refr[cid]<=0].astype(float).tolist());basals[cid].extend(unpack(z['lanes']['basal'])[cid][refr[cid]<=0].astype(float).tolist())
    assert m['eligible_counts']==list(map(len,gaps))
    def q90(x):
        a=sorted(x);i=.9*(len(a)-1);j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)
    shifts=np.clip([q90(g) for g in gaps],0.,8.).astype('<f4');np.testing.assert_array_equal(shifts,m['shifts'])
    amplitudes=np.minimum(1.,.1*np.array([np.median(x) for x in basals])).astype('<f4');np.testing.assert_array_equal(amplitudes,m['amplitudes']);assert np.all(amplitudes>0)
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    scores={};missing={};maxold={};swap_values={};basalmissing={};update_stats={}
    for arm in ARMS:
        ac=c['arms'][arm];d=len(labels[subjects[0]]);Ws={op:np.zeros((width(lane(op)),d),dtype='<f8') for op in OPS}
        old={k:[] for k in LANES};Q={};history={k:[] for k in LANES};clock=m['clock'][1];scores[arm]={};missing[arm]={'training':0,'read':0,'swap':0};maxold[arm]=0.;basalmissing[arm]=0;update_stats[arm]={op:{'applied':0,'refused':0,'ratio_max':0.} for op in OPS}
        def span(rows,w):
            if not rows:return np.empty((w,0),dtype=np.float64)
            _,ss,vh=np.linalg.svd(np.asarray(rows),full_matrices=False);return vh[ss>1e-10].T.copy()
        def read_row(r,s,t,chosen,values,lex=None):
            f=validate(r,s,t,arm,chosen,clock)
            section='swap' if lex is not None else 'read';missing[arm][section]+=int(any(v is None for v in f.values()));basalmissing[arm]+=int(f['basal'] is None)
            assert not r['writes']
            group='old' if chosen in groups['old'] else 'new'
            for op in OPS:
                k=lane(op);u=f[k];observed=r['predictions'].get(op)
                if u is None:assert observed is None;continue
                pred=u@Ws[op];np.testing.assert_allclose(pred,observed,rtol=0.,atol=1e-10)
                values[op][group].append((labels[chosen],pred))
                if lex is not None:lex[op][group].append((labels[s],pred))
            for k,u in f.items():
                if u is not None and history[k]:
                    predicted=max((float(u@v),j,key) for j,(v,key) in enumerate(history[k]))[2];assert r['nearest'][k]==predicted
                    values[k+'_nearest'][group].append((labels[chosen],labels[predicted]))
                    if lex is not None:lex[k+'_nearest'][group].append((labels[s],labels[predicted]))
        for part in ('old','new'):
            ph=ac['phases'][part];expected=[(s,t) for s in groups[part] for t in TRAIN];assert len(ph['training'])==len(expected)
            for r,(s,t) in zip(ph['training'],expected,strict=True):
                f=validate(r,s,t,arm,s,clock);clock+=8
                missing[arm]['training']+=int(any(v is None for v in f.values()));basalmissing[arm]+=int(f['basal'] is None)
                if r['first'] is None:assert not r['writes'];continue
                teacher=groups[part][(groups[part].index(s)+1)%len(groups[part])]
                for op in OPS:
                    k=lane(op);u=f[k];v=r['writes'][op];assigned=teacher if op.endswith('shuffled') else s;assert v['teacher']==assigned
                    prev=Ws[op];stat=update_stats[arm][op]
                    if op=='no_write' or u is None:
                        assert not v['applied'] and v['after_sha256']==pack(prev,'<f8')['sha256'];continue
                    cap=2 if op.endswith('2') or op.endswith('shuffled') else 1
                    all_seen='_all' in op or op.endswith('shuffled')
                    protected=[v for v,_ in history[k]] if all_seen else (old[k] if part=='new' and '_phase' in op else [])
                    q=span(protected,width(k)) if all_seen else (Q.get(k) if part=='new' and '_phase' in op else None)
                    direction=u if q is None else u-q@(q.T@u);n=float(np.linalg.norm(direction))
                    assert abs(v['n']-n)<=1e-12
                    if n<=1e-8:
                        assert not v['applied'] and v['after_sha256']==pack(prev,'<f8')['sha256'];stat['refused']+=1;continue
                    e=labels[assigned]-u@prev;delta=np.outer(direction/n,e)*min(cap,1/n);updated=prev+delta
                    ratio=float(np.linalg.norm(delta))/max(float(np.linalg.norm(e)),1e-30)
                    assert v['applied'] and abs(v['ratio']-ratio)<=1e-10 and ratio<=cap+1e-10
                    stat['applied']+=1;stat['ratio_max']=max(stat['ratio_max'],ratio)
                    if protected:
                        drift=float(np.max(abs(np.asarray(protected)@delta)));maxold[arm]=max(maxold[arm],drift);assert drift<=1e-9
                    assert v['after_sha256']==pack(updated,'<f8')['sha256'];coords+=updated.size;writes+=1;Ws[op]=updated
                for k,u in f.items():
                    if u is not None:
                        history[k].append((u,s))
                        if part=='old':old[k].append(u)
            if part=='old':
                Q={k:span(rs,width(k)) for k,rs in old.items()}
                assert ac['protected_ranks']=={k:v.shape[1] for k,v in Q.items()}
            for op in OPS:np.testing.assert_array_equal(Ws[op].view('<u8'),unpack(ph['operators'][op]).view('<u8'))
            expected=[(s,t) for s in subjects for t in HELD];assert len(ph['read'])==len(expected)
            values={op:{g:[] for g in groups} for op in (*OPS,*(k+'_nearest' for k in LANES))}
            for r,(s,t) in zip(ph['read'],expected,strict=True):read_row(r,s,t,s,values)
            scores[arm][part]={op:{g:summarise(v) for g,v in q.items()} for op,q in values.items()}
        if arm=='minimax':
            expected=[(s,t,subjects[(i+1)%len(subjects)]) for i,s in enumerate(subjects) for t in HELD];assert len(ac['swap'])==len(expected)
            values={op:{g:[] for g in groups} for op in (*OPS,*(k+'_nearest' for k in LANES))};lex={op:{g:[] for g in groups} for op in values}
            for r,(s,t,chosen) in zip(ac['swap'],expected,strict=True):read_row(r,s,t,chosen,values,lex)
            swap_values={k:{'swapped':summarise(values[k]['old']+values[k]['new']),'lexical':summarise(lex[k]['old']+lex[k]['new'])} for k in values}
        else:assert not ac['swap']
    assert ticks==3600
    A=scores['minimax']['old'];B=scores['minimax']['new'];P=B['basal_all2'];S=B['basal_shuffled'];N=B['no_write']
    def better(x,*ys,factor=.95):return x is not None and all(y is not None and x<factor*y for y in ys)
    def good(k):
        x=P[k]['mse'];return better(x,S[k]['mse'],N[k]['mse'],scores['static']['new']['basal_all2'][k]['mse'])
    sp=swap_values['basal_all2'];ns=swap_values['no_write']
    gates=dict(physical=basalmissing['minimax']==0,overlap=overlap['minimax']<overlap['static'],acquisition=all(good(k) for k in groups),retention=P['old']['mse'] is not None and A['basal_all2']['old']['mse'] is not None and P['old']['mse']<=A['basal_all2']['old']['mse']+.01,protected=maxold['minimax']<=1e-9,swapped=better(sp['swapped']['mse'],sp['lexical']['mse'],ns['swapped']['mse']))
    return dict(seed=seed,physical_ticks=ticks,input_coords=checks,actual_operator_updates=writes,operator_coords=coords,operator_bitwise=coords,physical_missing=missing,basal_missing=basalmissing,old_anchor_max_drift=maxold,scores=scores,swap=swap_values,updates=update_stats,max_overlap=overlap,gates=gates,qualified=all(gates.values()),scope='fresh increased-load native independent M and immutable capacity-aware role code; no native synapse learning')
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['gates'],v['physical_missing'],v['scores']['minimax']['new']['basal_all2'],v['swap']['basal_all2']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
