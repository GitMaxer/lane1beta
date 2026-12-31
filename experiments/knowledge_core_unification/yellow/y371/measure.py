"""Actual compact monotone contextual integration and exact source lifecycle."""
import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.bound_world import report
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import unpack
from ..y332.geometry import old_span
from ..y338.gateway import target
from ..y343.normalize import normalize
from ..y350.relation import world,key,centered,transform,PLACES
from ..y350.audit import independent_fit,project_independent
from ..y360.monotone import update
from ..y367.factor import Factor
from ..y370.store import Store
from ..y250.readout import metrics
from .gateway import FactorComposition,CTX

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,_,anchors,subjects,_,truth=world(seed)
    mem=HKB.acquire(body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256'];ac=c['arms']['factor'];base=Store(mem,m['owner']+':factor')
    paired=m['groups']['paired'];held=m['groups']['held'];features={k:{} for k in ('A',*CTX)};pins={k:{} for k in features}
    def observed(r):
        assert r['first'] is not None
        s,ctx=r['source'],r['context'];k=key(s,ctx);p,ps=qualified(mem,k);assert p==r['proof'] and canonical(ps)==canonical(r['pins'])
        z=r['rows'][r['first']];assert np.any(unpack(z['sources'])>=0)
        x=centered(unpack(z['lanes']['basal']),seed,'factor',ctx);assert x is not None
        physical=digest(canonical([base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
        return s,ctx,k,p,ps,z,x,physical
    M=np.zeros((256,32));xs=[];ys=[];initial_events=[]
    for r in ac['trainA']:
        s,ctx,k,p,ps,z,x,physical=observed(r);base.admit(k,p,ps,z['tick'],physical,x,expected_root=base.root)
        y=target(factual(body,_probe(k)).paired);M,_=update(M,x,y,xs,ys);xs.append(x);ys.append(y);initial_events.append((s,k,p,x,y))
        np.testing.assert_allclose(base.state,M,atol=1e-10,rtol=0.)
        features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical)
    for ctx in CTX:
        for r in ac['other'][ctx]:
            s,ctx,k,p,ps,z,x,physical=observed(r);features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical)
    g=FactorComposition(mem,base)
    for ctx in CTX:
        for s in paired:
            ap,aps=qualified(mem,key(s,'A'));bp,bps=qualified(mem,key(s,ctx))
            g.admit(s,ctx,ap,bp,aps,bps,digest(canonical([pins['A'][s],pins[ctx][s]])),features['A'][s],features[ctx][s],expected_root=g.root)
    for p in g._pairs:assert (p.ya is None and p.yb is None)==(p.ctx in ('D','E'))
    for ctx in CTX:
        assert g._transforms[ctx]==ac['transforms'][ctx];np.testing.assert_array_equal(g._charts[ctx],unpack(ac['charts'][ctx]))
    requests=[];Arows=[];labels={k:[] for k in ('A',*CTX)}
    for r in ac['read']:
        s,ctx,k,p,ps,z,x,physical=observed(r);y=target(factual(body,_probe(k)).paired)
        if ctx=='A':Arows.append((s,x,y))
        else:requests.append((s,ctx,x,p,ps,physical));labels[ctx].append(y)
    # Fixed interleaving across ordered contexts, no selection from held values.
    order=np.random.default_rng(seed+77).permutation(len(requests));requests=[requests[i] for i in order]
    def scalar(rows):
        z=np.empty((len(rows),32))
        for ctx in dict.fromkeys(r[1] for r in rows):
            plan=g.issue(ctx)
            for i,(s,c,x,p,ps,physical) in enumerate(rows):
                if c==ctx:z[i]=g.predict(s,c,x,plan,capture_proof=p,capture_pins=ps,physical_pin=physical)
        return z
    def batch(rows):
        return g.predict_many(rows,g.issue_many(tuple(dict.fromkeys(r[1] for r in rows))))
    S=scalar(requests);B=batch(requests);np.testing.assert_allclose(B,S,atol=1e-12,rtol=0.)
    elapsed={}
    for name,f in (('scalar',scalar),('batch',batch)):
        tt=[]
        for _ in range(3):t=time.perf_counter();z=f(requests);tt.append(time.perf_counter()-t);np.testing.assert_allclose(z,B,atol=1e-12,rtol=0.)
        elapsed[name]=float(np.median(tt))
    scores={ctx:[] for ctx in ('A',*CTX)};plan=base.issue();coords=0;refdiff=0.;refusals=0;actions=[]
    for s,x,y in Arows:
        got=base.predict(key(s,'A'),x,plan);expected=x@M;np.testing.assert_allclose(got,expected,atol=1e-12,rtol=0.);coords+=32;refdiff=max(refdiff,float(np.max(abs(got-expected))));scores['A'].append((y,got))
    def deny(f):
        nonlocal refusals
        try:f()
        except (ValueError,AssertionError):refusals+=1;return
        raise AssertionError('stale or absent accepted')
    def dense_rebuild():
        dense=np.zeros((256,32));xs=[];ys=[];f=Factor(256,32)
        for s,k,p,x,y in initial_events:
            try:current,_=qualified(mem,k)
            except (ValueError,AssertionError):continue
            if p!=current:continue
            dense,_=update(dense,x,y,xs,ys);f.add(x,y);xs.append(x);ys.append(y)
        np.testing.assert_array_equal(f.dense,base.state);np.testing.assert_allclose(dense,base.state,atol=1e-10,rtol=0.)
        return dense,old_span(xs,256)
    def independent_charts():
        D={};T={}
        for ctx in CTX:
            ps=[p for p in g._pairs if p.ctx==ctx]
            if not ps:continue
            D[ctx]=np.stack([p.x.mean(axis=0) for p in ps]).mean(axis=0)-np.stack([p.z.mean(axis=0) for p in ps]).mean(axis=0)
            if ctx in ('B','C'):
                v=independent_fit([p.ya for p in ps],[p.yb for p in ps])
                if v is not None:T[ctx]=v
        def combine(p,q):
            return dict(dest=[q['dest'][p['dest'][i]] for i in range(8)],triangle=[[q['triangle'][p['dest'][i]][p['triangle'][i][j]] for j in range(3)] for i in range(8)])
        if 'B' in T and 'C' in T:T['D']=combine(T['B'],T['C']);T['E']=combine(T['C'],T['B'])
        return D,T
    def check_chart(initial=False):
        nonlocal coords,refdiff
        dense,Q=dense_rebuild();D,T=independent_charts();assert g._transforms==T and set(g._charts)==set(D)
        for ctx in D:np.testing.assert_array_equal(D[ctx],g._charts[ctx])
        rr=[];expected=[]
        for row in requests:
            s,ctx,x,p,ps,physical=row
            if ctx not in D or ctx not in T:continue
            try:newp,_=qualified(mem,key(s,ctx))
            except (ValueError,AssertionError):newp=None
            if p!=newp:continue
            z=x+D[ctx];z/=np.linalg.norm(z);u,rho=normalize(z,dense,Q)
            if u is None:continue
            rr.append(row);expected.append(project_independent(transform(u,T[ctx])))
        if rr:
            got=batch(rr);np.testing.assert_allclose(got,expected,atol=1e-12,rtol=0.);coords+=got.size;refdiff=max(refdiff,float(np.max(abs(got-expected))))
            if initial:
                for row,p in zip(rr,got,strict=True):scores[row[1]].append((target(factual(body,_probe(key(row[0],row[1]))).paired),p))
        return len(rr)
    assert check_chart(True)==64
    for kind,s,ctx in (('withdraw_D_geometry',paired[-1],'D'),('same_value_C_revision',paired[-2],'C'),('withdraw_A',paired[0],'A'),('held_E_revision',held[0],'E')):
        oldplan=g.issue_many(tuple(k for k in CTX if k in g._transforms and k in g._charts));prior=base.state
        if 'revision' in kind:body.write(report('obs-'+ctx+'-'+s,'red',s,truth[s,ctx],revision=1,place=PLACES[ctx]),expected_prior=0)
        else:
            _,ps=qualified(mem,key(s,ctx));body.revoke(ps[0])
        deny(lambda:g.predict_many(requests,oldplan));mem=mem.refresh();r=g.refresh(mem);deny(lambda:g.predict_many(requests,oldplan))
        if ctx!='A':np.testing.assert_array_equal(base.state,prior)
        else:assert all(v==1 for v in r['revoked'].values())
        if kind=='held_E_revision':
            plan=g.issue_many(tuple(k for k in CTX if k in g._transforms and k in g._charts))
            deny(lambda:g.predict_many(requests,plan))
        actions.append(dict(kind=kind,retained=r['retained'],revoked=r['revoked'],read_count=check_chart(),base=r['base']))
    for p in tuple(g._pairs):
        if p.ctx=='B':
            _,ps=qualified(mem,key(p.source,'B'));body.revoke(ps[0]);mem=mem.refresh()
    r=g.refresh(mem);assert r['retained']['B']==0 and 'D' not in r['identified'] and 'E' not in r['identified']
    deny(lambda:g.issue_many(('D','E')))
    check_chart()
    return dict(seed=seed,physical_admissions=32,calibration_pairs=32,held_rows=80,checked_read_coordinates=coords,max_reference_difference=refdiff,
        metrics={k:metrics(np.stack([v[0] for v in rows]),np.stack([v[1] for v in rows])) for k,rows in scores.items()},elapsed=elapsed,batch_speed=elapsed['scalar']/elapsed['batch'],refusals=refusals,actions=actions,qualified=True,new_physical_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
