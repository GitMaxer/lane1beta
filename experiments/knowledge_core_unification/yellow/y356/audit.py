"""Independent generator-only physical chart and zero composed-context exposure audit."""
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
from ..y350.relation import world,key,code,transform,compose,CONTEXT
from .native import SEEDS,ARMS,TRAIN,HELD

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
    c=doc['capture'];m=c['manifest'];seed=m['seed'];assert seed in SEEDS and c['physical_ticks']==2320 and c['calibration_ticks']==16 and c['rollback_exact'] and c['no_native_training'] and m['protocol']=='Y356-v1' and m['only_theta']
    body,names,anchors,subjects,mapping,_=world(seed);a=Memory.acquire(body,('sense',),width=256,seed=seed);b=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512'];assert anchors==m['anchors'] and subjects==m['subjects']
    groups=dict(paired=subjects[:8],held=subjects[8:]);assert groups==m['groups'];truth=m['truth'];labels={}
    for s in names:
        for ctx in CONTEXT if s in subjects else ('A',):
            k=key(s,ctx);p,pins=qualified(a,k);assert (p,pins)==qualified(b,k);v=truth[ctx][s]
            assert 'target' not in v and tuple(v['key'])==k and v['proof']==p and canonical(pins)==canonical(v['pins'])
            np.testing.assert_array_equal(independent_address(k,None),v['address']);labels[s,ctx]=target(factual(body,_probe(k)).paired)
    def permutation(zone,ctx):
        b=np.random.default_rng(seed+8513+zone*193).permutation(128);c=np.random.default_rng(seed+18311+zone*197).permutation(128)
        return {'A':np.arange(128),'B':b,'C':c,'D':c[b],'E':b[c]}[ctx]
    def drive(arm,s,ctx,template):
        if arm=='factor':
            d=[np.asarray(independent_selected(('Y350-subject-role-v1',s,'agent','patient'),z,None)) for z in range(2)]
            return [permutation(z,ctx)[x].tolist() for z,x in enumerate(d)]
        return [independent_selected(key(s,ctx),z,None) for z in range(2)]
    def feature(z,arm,ctx,wrong=False):
        a=unpack(z['lanes']['basal']).astype(float);a=a-a.mean(axis=1,keepdims=True)
        if arm=='factor' and ctx!='A':
            pctx={'D':'E','E':'D'}.get(ctx,ctx) if wrong else ctx
            a=np.stack([a[z,permutation(z,pctx)] for z in range(2)])
        x=a.reshape(-1);n=np.linalg.norm(x);return x/n if n>1e-12 else None
    def raw_center(z,ctx):
        a=unpack(z['lanes']['basal']).astype(float);a=a-a.mean(axis=1,keepdims=True)
        return np.stack([a[i,permutation(i,ctx)] for i in range(2)])
    def generator_fit(A,B,C):
        I=np.eye(128);n=[];res=[]
        for i in range(2):
            L=np.concatenate((I[permutation(i,'B')]-I,I[permutation(i,'C')]-I));b=np.concatenate((B[i]-A[i],C[i]-A[i]))
            v=np.linalg.solve(L.T@L+.001*I,L.T@b);v-=v.mean();n.append(v);res.append(float(np.linalg.norm(L@v-b)))
        return np.stack(n),res
    def generator_apply(z,n,ctx,wrong=False):
        x=raw_center(z,ctx);use={'D':'E','E':'D'}.get(ctx,ctx) if wrong else ctx
        v=x+np.stack([n[i]-n[i,permutation(i,use)] for i in range(2)]);u=v.reshape(-1);length=float(np.linalg.norm(u));return None if length<=1e-12 else u/length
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
        clock=m['clock'][1];M=np.zeros((256,32));history=[];A={};pairs={'B':{},'C':{}};AG={};BG={k:{} for k in ('B','C')};RG={k:[] for k in ('A','B','C')};missing[arm]={k:0 for k in ('A','B','C','D','E','read')};drifts[arm]=0.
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
            if s in groups['paired']:AG.setdefault(s,[]).append(u);RG['A'].append(raw_center(z,'A'))
        np.testing.assert_array_equal(M.view('<u8'),unpack(ac['operator']).view('<u8'));pin=pack(M,'<f8')['sha256']
        if history:
            _,ss,vh=np.linalg.svd(np.asarray(history),full_matrices=False);Q=vh[ss>1e-10].T.copy()
        else:Q=np.empty((256,0))
        expected=[(s,t) for s in groups['paired'] for t in TRAIN]
        assert set(ac['other'])=={'B','C'}
        for ctx in ('B','C'):
            assert len(ac['other'][ctx])==len(expected)
            for r,(s,t) in zip(ac['other'][ctx],expected,strict=True):
                z=validate(r,s,ctx,t,arm,clock);clock+=8;assert r['write'] is None and not r['predictions'] and s not in groups['held']
                if z is None:missing[arm][ctx]+=1;assert r['pair'] is None;continue
                u=feature(z,arm,ctx)
                if u is not None:BG[ctx].setdefault(s,[]).append(u);RG[ctx].append(raw_center(z,ctx))
                if ctx in ('B','C') and s in A:
                    y=labels[s,ctx];np.testing.assert_array_equal(r['pair'],y);pairs[ctx][s]=(A[s],y)
                else:assert r['pair'] is None
        orders={ctx:[s for s in groups['paired'] if s in pairs[ctx]] for ctx in ('B','C')};assert orders==ac['paired_sources'];paired[arm]={k:len(v) for k,v in orders.items()};T={}
        for ctx in ('B','C'):
            order=orders[ctx];T[ctx]=independent_fit([pairs[ctx][s][0] for s in order],[pairs[ctx][s][1] for s in order]) if order else None
        def composition(P,Q):
            # Independent matrix basis evaluation is used to verify the two ordered maps.
            dest=[];triangle=[]
            for i in range(8):
                out=[]
                for l in range(3):
                    x=np.zeros((8,4));x[i,0]=1;x[i,l+1]=1;v=transform(transform(x.reshape(32),P),Q).reshape(8,4);j=int(np.argmax(v[:,0]));out.append((j,int(np.argmax(v[j,1:]))))
                assert len({j for j,_ in out})==1;dest.append(out[0][0]);triangle.append([p for _,p in out])
            return dict(dest=dest,triangle=triangle)
        if T['B'] is not None and T['C'] is not None:T['D']=composition(T['B'],T['C']);T['E']=composition(T['C'],T['B'])
        assert T==ac['transforms'];transform_exact[arm]=T.get('B')==code(mapping[0]) and T.get('C')==code(mapping[1]) and T.get('D')!=T.get('E');assert pin==pack(M,'<f8')['sha256']
        D={}
        for ctx in ('B','C'):
            if all(len(AG.get(s,()))==len(BG[ctx].get(s,()))==2 for s in groups['paired']):
                D[ctx]=np.stack([np.mean(AG[s],axis=0) for s in groups['paired']]).mean(axis=0)-np.stack([np.mean(BG[ctx][s],axis=0) for s in groups['paired']]).mean(axis=0)
        chart_pairs[arm]=len(D)==2;assert set(D)==set(ac['charts'])
        for ctx,d in D.items():np.testing.assert_array_equal(unpack(ac['charts'][ctx]),d)
        nuisance=None;means={}
        if all(len(RG[k])==16 for k in ('A','B','C')):
            means={k:np.mean(v,axis=0) for k,v in RG.items()};nuisance,residual=generator_fit(means['A'],means['B'],means['C'])
            np.testing.assert_array_equal(unpack(ac['generator_background']),nuisance);np.testing.assert_allclose(ac['generator_residual'],residual,atol=1e-12,rtol=0.)
        else:assert ac['generator_background'] is None
        expected=[(s,ctx,t) for ctx in ('A','B','C','D','E') for s in groups['held'] for t in HELD];assert len(ac['read'])==len(expected)
        vals={ctx:{k:[] for k in ('native','raw','unaligned','A_only','wrong_correction','wrong_order','no_T','additive','teacher_upper')} for ctx in ('A','B','C','D','E')};rhos[arm]={ctx:[] for ctx in ('B','C','D','E')}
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
            if ctx=='A':np.testing.assert_allclose(m0,pred,atol=1e-10,rtol=0.);vals[ctx]['native'].append((y,pred));continue
            t0=T.get(ctx)
            if t0 is None:
                assert r['predictions'].get('raw') is None;continue
            raw=transform(pred,t0);np.testing.assert_allclose(r['predictions']['raw'],raw,atol=1e-10,rtol=0.);vals[ctx]['raw'].append((y,raw));vals[ctx]['teacher_upper'].append((y,transform(labels[s,'A'],t0)))
            if nuisance is None:assert m0 is None;continue
            variants=[('native',generator_apply(z,nuisance,ctx)),('unaligned',u),('A_only',generator_apply(z,means['A'],ctx)),('wrong_correction',generator_apply(z,nuisance,ctx,True))]
            if ctx in ('D','E') and D.get('B') is not None and D.get('C') is not None:variants.append(('additive',shift(u,D['B']+D['C'])))
            for name,x in variants:
                q,rho=predgain(x);value=r['predictions'].get(name)
                if q is None:
                    assert value is None
                    if name=='native':missing[arm]['read']+=1
                else:
                    v=project_independent(transform(q,t0));np.testing.assert_allclose(value,v,atol=1e-10,rtol=0.);vals[ctx][name].append((y,v))
                if name=='native':
                    if rho is None:assert r['predictions']['rho'] is None
                    else:
                        assert abs(r['predictions']['rho']-rho)<=1e-12;rhos[arm][ctx].append(rho)
                    if q is None:assert r['predictions']['no_T'] is None
                    else:
                        p=project_independent(q);np.testing.assert_allclose(r['predictions']['no_T'],p,atol=1e-10,rtol=0.);vals[ctx]['no_T'].append((y,p))
                        if ctx in ('D','E'):
                            other=T.get('E' if ctx=='D' else 'D');p=project_independent(transform(q,other));np.testing.assert_allclose(r['predictions']['wrong_order'],p,atol=1e-10,rtol=0.);vals[ctx]['wrong_order'].append((y,p))
        assert pin==pack(M,'<f8')['sha256'];scores[arm]={ctx:{k:summarise(v) for k,v in vv.items()} for ctx,vv in vals.items()}
    assert ticks==2320;f=scores['factor']
    def better(x,*ys):return x is not None and all(y is not None and x<.95*y for y in ys)
    def good(ctx):
        v=f[ctx];p=v['native'];return better(p['mse'],v['wrong_order']['mse'],v['unaligned']['mse'],v['additive']['mse'],v['A_only']['mse'],v['wrong_correction']['mse'],scores['full'][ctx]['native']['mse'],scores['full'][ctx]['raw']['mse'])
    gates=dict(physical=not any(missing['factor'].values()) and all(f[k]['native']['count']==16 for k in ('D','E')) and chart_pairs['factor'] and all(len(rhos['factor'][k])==16 and min(rhos['factor'][k])>=.25 for k in ('D','E')),composition=all(good(k) for k in ('D','E')),presence=all(f[k]['native']['mse'] is not None and f[k]['native']['mask_balanced_accuracy']>=.90 for k in ('D','E')),protected=drifts['factor']<=1e-9,identified=transform_exact['factor'] and all(v==8 for v in paired['factor'].values()))
    return dict(seed=seed,physical_ticks=ticks,input_coordinates=checks,actual_operator_updates=updates,operator_bitwise_coords=coords,physical_missing=missing,old_anchor_max_drift=drifts,transform_exact=transform_exact,paired_sources=paired,chart_pairs=chart_pairs,rho=rhos,scores=scores,gates=gates,qualified=all(gates.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['gates'],[(k,z['D']['native'],z['E']['native']) for k,z in v['scores'].items()]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
