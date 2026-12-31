"""Independent geometry means, valid field projection, teacher split and actual native read audit."""
import argparse,json
from itertools import permutations
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y295.native import unpack,pack,QUERIES
from ..y313.audit import independent_address,mix
from ..y327.audit import independent_selected
from ..y250.readout import target,metrics
from ..y340.relation import world,key,code,transform
from .native import SEEDS,ARMS,TRAIN,HELD,CONTEXT

def independent_fit(A,B):
    A=np.asarray(A,dtype=float).reshape(-1,8,4);B=np.asarray(B,dtype=float).reshape(-1,8,4)
    if not len(A):return None
    perms=list(permutations(range(3)));cost=np.zeros((8,8));pick={};ties={}
    for i in range(8):
        for j in range(8):
            errs=[]
            for p in perms:
                pred=A[:,i].copy()
                for k,v in enumerate(p):pred[:,v+1]=A[:,i,k+1]
                errs.append(float(np.sum((B[:,j]-pred)**2)))
            ranks=sorted(range(6),key=lambda q:errs[q]);cost[i,j]=errs[ranks[0]];pick[i,j]=perms[ranks[0]];ties[i,j]=errs[ranks[1]]-errs[ranks[0]]<=1e-10
    ranks=sorted((sum(cost[i,j] for i,j in enumerate(p)),p) for p in permutations(range(8)))
    v,p=ranks[0]
    if ranks[1][0]-v<=1e-10 or any(ties[i,j] for i,j in enumerate(p)):return None
    return dict(dest=list(p),triangle=[list(pick[i,j]) for i,j in enumerate(p)])

def project_independent(z):
    out=[]
    for block in np.asarray(z,dtype=float).reshape(8,4):
        a,b=float(block[0]),block[1:];candidates=[np.zeros(4)]
        for mask in range(1,8):
            ix=[i for i in range(3) if mask&(1<<i)];k=len(ix);total=float(sum(b[i] for i in ix))
            for theta in ((total-a)/(k+1),(total-1)/k):
                p=np.zeros(3);p[ix]=b[ix]-theta
                mass=float(p.sum())
                if np.all(p>=-1e-12) and -1e-12<=mass<=1.+1e-12:candidates.append(np.r_[mass,p])
        out.append(min(candidates,key=lambda x:float(np.sum((x-block)**2))))
    return np.concatenate(out)

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];assert seed in SEEDS and c['physical_ticks']==2704 and c['calibration_ticks']==16 and c['rollback_exact'] and c['no_native_training'] and m['protocol']=='Y348-v1' and m['only_theta']
    body,names,anchors,subjects,mapping,_=world(seed);a=Memory.acquire(body,('sense',),width=256,seed=seed);b=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512'];assert anchors==m['anchors'] and subjects==m['subjects']
    groups=dict(paired=subjects[:8],held=subjects[8:]);assert groups==m['groups'];truth=m['truth'];labels={}
    for s in names:
        for ctx in ('A','B') if s in subjects else ('A',):
            k=key(s,ctx);p,pins=qualified(a,k);assert (p,pins)==qualified(b,k);v=truth[ctx][s]
            assert 'target' not in v and tuple(v['key'])==k and v['proof']==p and canonical(pins)==canonical(v['pins'])
            np.testing.assert_array_equal(independent_address(k,None),v['address']);labels[s,ctx]=target(factual(body,_probe(k)).paired)
    def permutation(zone):return np.random.default_rng(seed+8513+zone*193).permutation(128)
    def drive(arm,s,ctx,template):
        salt=(TRAIN+HELD).index(template)
        if arm=='factor':
            d=[np.asarray(independent_selected(('Y339-subject-role-v1',s,'agent','patient'),z,None)) for z in range(2)]
            return [(permutation(z)[x] if ctx=='B' else x).tolist() for z,x in enumerate(d)]
        return [independent_selected(key(s,ctx),z,salt if arm=='sham' else None) for z in range(2)]
    def feature(z,arm,ctx,wrong=False):
        a=unpack(z['lanes']['basal']).astype(float);a=a-a.mean(axis=1,keepdims=True)
        if ctx=='B' and arm!='full':a=np.stack([a[z,np.roll(permutation(z),1) if wrong else permutation(z)] for z in range(2)])
        x=a.reshape(-1);n=np.linalg.norm(x);return x/n if n>1e-12 else None
    obs={};ticks=checks=updates=coords=0
    def validate(r,s,ctx,t,arm,clock,cal=False):
        nonlocal ticks,checks
        assert r['source']==s and r['cue']==(t.format(s) if cal else t.format(s,CONTEXT[ctx]));k=key(s,ctx)
        assert canonical(r['pins'])==canonical(truth[ctx][s]['pins'])
        if not cal:assert r['context']==ctx and r['proof']==truth[ctx][s]['proof']
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);expected=mix(cue,independent_address(k,None));np.testing.assert_allclose(x,expected.astype('<f4').astype(float),atol=2e-6,rtol=0.);checks+=64
        d0=(s,ctx,t);v=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
        if d0 in obs:assert obs[d0]==v
        else:obs[d0]=v
        assert r['drive']==(None if cal else drive(arm,s,ctx,t))
        first=None;frames=r['rows'];assert len(frames)==(4 if cal else 8)
        for i,z in enumerate(frames):
            assert z['tick']==clock+1+i;raw=unpack(z['raw']);q=unpack(z['sources']);assert raw.shape==q.shape==(128,) and np.all((q>=-2)&(q<=1));assert np.array_equal(q==-1,raw==0) and np.count_nonzero(q>=0)==z['current_events']
            assert all(unpack(v).shape==(2,128) and np.isfinite(unpack(v)).all() for v in z['lanes'].values())
            if z['current_events'] and first is None:first=i
        assert first==r['first'];ticks+=len(frames);return None if first is None else frames[first]
    gaps=[[],[]];basals=[[],[]]
    for s,r in zip(anchors,m['cal'],strict=True):
        z=validate(r,s,'A',QUERIES[0],'full',m['clock'][1],True);assert z is not None
        v=unpack(z['lanes']['voltage']);th=unpack(z['lanes']['threshold']);refr=unpack(z['lanes']['refractory'])
        for cid in z['active']:
            gaps[cid].extend((v[cid]-th[cid])[refr[cid]<=0].astype(float).tolist());basals[cid].extend(unpack(z['lanes']['basal'])[cid][refr[cid]<=0].astype(float).tolist())
    def q90(x):
        a=sorted(x);i=.9*(len(a)-1);j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)
    shifts=np.clip([q90(g) for g in gaps],0.,8.).astype('<f4');np.testing.assert_array_equal(shifts,m['shifts']);amp=np.minimum(1.,.1*np.array([np.median(x) for x in basals])).astype('<f4');np.testing.assert_array_equal(amp,m['amplitudes']);assert m['eligible_counts']==list(map(len,gaps))
    scores={};missing={};drifts={};transform_exact={};paired={};chart_pairs={};rhos={}
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    for arm,ac in c['arms'].items():
        clock=m['clock'][1];M=np.zeros((256,32));history=[];A={};pairs={};AG={};BG={};missing[arm]={'A':0,'B':0,'read':0};drifts[arm]=0.
        expected=[(s,t) for s in subjects for t in TRAIN];assert len(ac['trainA'])==len(expected)
        for r,(s,t) in zip(ac['trainA'],expected,strict=True):
            z=validate(r,s,'A',t,arm,clock);clock+=8;u=None if z is None else feature(z,arm,'A')
            assert r['pair'] is None and not r['predictions']
            if u is None:missing[arm]['A']+=1;assert r['write'] is None;continue
            y=labels[s,'A'];v=r['write'];np.testing.assert_array_equal(v['teacher'],y)
            if history:
                _,ss,vh=np.linalg.svd(np.asarray(history),full_matrices=False);Q=vh[ss>1e-10].T.copy()
            else:Q=np.empty((256,0))
            direction=u-Q@(Q.T@u);n=float(np.linalg.norm(direction));assert abs(v['n']-n)<=1e-12
            if n>1e-8:
                e=y-u@M;delta=np.outer(direction/n,e)*min(2,1/n);new=M+delta
                assert v['applied'];updates+=1;coords+=M.size
                if history:
                    drift=float(np.max(abs(np.asarray(history)@delta)));drifts[arm]=max(drifts[arm],drift);assert drift<=1e-9
                M=new
            else:assert not v['applied']
            assert v['after_sha256']==pack(M,'<f8')['sha256'];history.append(u);A[s]=y
            if s in groups['paired']:AG.setdefault(s,[]).append(u)
        np.testing.assert_array_equal(M.view('<u8'),unpack(ac['operator']).view('<u8'));pin=pack(M,'<f8')['sha256']
        if history:
            _,ss,vh=np.linalg.svd(np.asarray(history),full_matrices=False);Q=vh[ss>1e-10].T.copy()
        else:Q=np.empty((256,0))
        expected=[(s,t) for s in groups['paired'] for t in TRAIN];assert len(ac['trainB'])==len(expected)
        for r,(s,t) in zip(ac['trainB'],expected,strict=True):
            z=validate(r,s,'B',t,arm,clock);clock+=8;assert r['write'] is None and not r['predictions'] and s not in groups['held']
            if z is not None:
                u=feature(z,arm,'B')
                if u is not None:BG.setdefault(s,[]).append(u)
            if z is None or s not in A:missing[arm]['B']+=1;assert r['pair'] is None;continue
            y=labels[s,'B'];np.testing.assert_array_equal(r['pair'],y);pairs[s]=(A[s],y)
        order=[s for s in groups['paired'] if s in pairs];assert order==ac['paired_sources'];paired[arm]=len(order);T=independent_fit([pairs[s][0] for s in order],[pairs[s][1] for s in order]) if order else None
        assert T==ac['transform'];transform_exact[arm]=T==code(mapping);assert pin==pack(M,'<f8')['sha256']
        D=None
        if all(len(AG.get(s,()))==len(BG.get(s,()))==2 for s in groups['paired']):
            D=np.stack([np.mean(AG[s],axis=0) for s in groups['paired']]).mean(axis=0)-np.stack([np.mean(BG[s],axis=0) for s in groups['paired']]).mean(axis=0)
        chart_pairs[arm]=D is not None;assert (ac['chart'] is None)==(D is None)
        if D is not None:np.testing.assert_array_equal(unpack(ac['chart']),D)
        expected=[(s,ctx,t) for ctx in ('A','B') for s in subjects for t in HELD];assert len(ac['read'])==len(expected)
        vals={k:[] for k in ('A','B_paired','B_held','raw','unaligned','wrong_sign','wrong_inverse','no_T','no_gain','teacher_upper')};rhos[arm]=[]
        def shift(x,d):
            if x is None:return None
            v=x+d;n=float(np.linalg.norm(v));return None if n<=1e-12 else v/n
        def predgain(x):
            if x is None:return None,None
            rho=float(np.linalg.norm(Q.T@x))
            return (None if rho<.25 else (x@M)/max(.5,rho)),rho
        for r,(s,ctx,t) in zip(ac['read'],expected,strict=True):
            z=validate(r,s,ctx,t,arm,clock);u=None if z is None else feature(z,arm,ctx);assert r['write'] is None and r['pair'] is None
            if u is None:missing[arm]['read']+=1;assert not r['predictions'];continue
            pred=u@M;y=labels[s,ctx];m0=r['predictions'].get('native')
            if ctx=='A':np.testing.assert_allclose(m0,pred,atol=1e-10,rtol=0.);vals['A'].append((y,pred));continue
            if T is None:
                assert r['predictions'].get('raw') is None;continue
            raw=transform(pred,T);np.testing.assert_allclose(r['predictions']['raw'],raw,atol=1e-10,rtol=0.)
            if s in groups['held']:vals['raw'].append((y,raw));vals['teacher_upper'].append((y,transform(labels[s,'A'],T)))
            if D is None:assert m0 is None;continue
            al=shift(u,D);wrong=shift(feature(z,arm,ctx,True),D)
            for name,x in (('native',al),('unaligned',u),('wrong_sign',shift(u,-D)),('wrong_inverse',wrong)):
                q,rho=predgain(x);value=r['predictions'].get(name)
                if q is None:
                    assert value is None
                    if name=='native':missing[arm]['read']+=1
                else:
                    v=project_independent(transform(q,T));np.testing.assert_allclose(value,v,atol=1e-10,rtol=0.)
                    if name=='native':vals['B_paired' if s in groups['paired'] else 'B_held'].append((y,v))
                    elif s in groups['held']:vals[name].append((y,v))
                if name=='native' and x is not None:
                    assert abs(r['predictions']['rho']-rho)<=1e-12
                    if s in groups['held']:rhos[arm].append(rho)
                    if q is None:assert r['predictions']['no_T'] is None
                    else:
                        p=project_independent(q);np.testing.assert_allclose(r['predictions']['no_T'],p,atol=1e-10,rtol=0.)
                        if s in groups['held']:vals['no_T'].append((y,p))
                    p=project_independent(transform(x@M,T));np.testing.assert_allclose(r['predictions']['no_gain'],p,atol=1e-10,rtol=0.)
                    if s in groups['held']:vals['no_gain'].append((y,p))
        assert pin==pack(M,'<f8')['sha256'];scores[arm]={k:summarise(v) for k,v in vals.items()}
    assert ticks==2704;f=scores['factor'];P=f['B_held']
    def better(x,*ys):return x is not None and all(y is not None and x<.95*y for y in ys)
    gates=dict(physical=not any(missing['factor'].values()) and P['count']==16 and chart_pairs['factor'] and len(rhos['factor'])==16 and min(rhos['factor'])>=.25,composition=better(P['mse'],f['raw']['mse'],f['unaligned']['mse'],scores['full']['B_held']['mse'],scores['sham']['B_held']['mse'],f['wrong_sign']['mse'],f['wrong_inverse']['mse'],f['no_T']['mse']),presence=P['mse'] is not None and P['mask_balanced_accuracy']>=.90,protected=drifts['factor']<=1e-9,identified=transform_exact['factor'] and paired['factor']==8)
    return dict(seed=seed,physical_ticks=ticks,input_coordinates=checks,actual_operator_updates=updates,operator_bitwise_coords=coords,physical_missing=missing,old_anchor_max_drift=drifts,transform_exact=transform_exact,paired_sources=paired,chart_pairs=chart_pairs,rho=rhos,scores=scores,gates=gates,qualified=all(gates.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['gates'],[(k,z['B_held']) for k,z in v['scores'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
