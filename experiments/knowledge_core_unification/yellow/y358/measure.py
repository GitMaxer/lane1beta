"""Actual ordered context chart lifecycle, independent retained-data replay."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from experiments.knowledge_core_unification.hkb.bound_world import report
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import unpack
from ..y338.gateway import CurrentM
from ..y332.geometry import old_span
from ..y334.secant import step
from ..y343.normalize import normalize
from ..y350.relation import world,key,centered,transform,PLACES
from ..y350.audit import independent_fit,project_independent
from .gateway import Composition,CTX

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,_,anchors,subjects,_,truth=world(seed)
    mem=HKB.acquire(body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256'];ac=c['arms']['factor'];base=CurrentM(mem,m['owner']+':factor')
    paired=m['groups']['paired'];held=m['groups']['held'];features={k:{} for k in ('A',*CTX)};pins={k:{} for k in features}
    def observed(r):
        assert r['first'] is not None
        s,ctx=r['source'],r['context'];k=key(s,ctx);p,ps=qualified(mem,k)
        assert p==r['proof'] and canonical(ps)==canonical(r['pins'])
        z=r['rows'][r['first']];assert np.any(unpack(z['sources'])>=0)
        x=centered(unpack(z['lanes']['basal']),seed,'factor',ctx);assert x is not None
        physical=digest(canonical([base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
        return s,ctx,k,p,ps,z,x,physical
    for r in ac['trainA']:
        s,ctx,k,p,ps,z,x,physical=observed(r);base.admit(k,p,ps,z['tick'],physical,x,expected_root=base.root)
        features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical)
    np.testing.assert_array_equal(base.state,unpack(ac['operator']))
    for ctx in CTX:
        for r in ac['other'][ctx]:
            s,ctx,k,p,ps,z,x,physical=observed(r);features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical)
    g=Composition(mem,base)
    for ctx in CTX:
        for s in paired:
            a,b=key(s,'A'),key(s,ctx);ap,apins=qualified(mem,a);bp,bpins=qualified(mem,b)
            g.admit(s,ctx,ap,bp,apins,bpins,digest(canonical([pins['A'][s],pins[ctx][s]])),features['A'][s],features[ctx][s],expected_root=g.root)
    for p in g._pairs:
        assert (p.ya is None and p.yb is None)==(p.ctx in ('D','E'))
    for ctx in CTX:
        assert g._transforms[ctx]==ac['transforms'][ctx];np.testing.assert_array_equal(g._charts[ctx],unpack(ac['charts'][ctx]))
    reads={k:[] for k in ('D','E')}
    for r in ac['read']:
        if r['context'] not in reads or r['source'] not in held:continue
        s,ctx,k,p,ps,z,x,physical=observed(r);reads[ctx].append((s,ctx,x,p,ps,physical,r['predictions']['native']))
    refusals=0;coords=0;native_coords=0;actions=[]
    def denied(f):
        nonlocal refusals
        try:f()
        except (ValueError,AssertionError):refusals+=1;return
        raise AssertionError('stale or absent accepted')
    def read(row,plan):
        s,ctx,x,p,ps,physical,_=row;return g.predict(s,ctx,x,plan,capture_proof=p,capture_pins=ps,physical_pin=physical)
    def independently_derived():
        charts={};T={}
        for ctx in CTX:
            ps=[p for p in g._pairs if p.ctx==ctx]
            if not ps:continue
            charts[ctx]=np.stack([p.x.mean(axis=0) for p in ps]).mean(axis=0)-np.stack([p.z.mean(axis=0) for p in ps]).mean(axis=0)
            if ctx in ('B','C'):
                v=independent_fit([p.ya for p in ps],[p.yb for p in ps])
                if v is not None:T[ctx]=v
        def combine(p,q):
            return dict(dest=[q['dest'][p['dest'][i]] for i in range(8)],triangle=[[q['triangle'][p['dest'][i]][p['triangle'][i][j]] for j in range(3)] for i in range(8)])
        if 'B' in T and 'C' in T:T['D']=combine(T['B'],T['C']);T['E']=combine(T['C'],T['B'])
        return charts,T
    def check_chart(initial=False):
        nonlocal coords,native_coords
        D,T=independently_derived();assert T==g._transforms and set(D)==set(g._charts)
        for ctx in D:np.testing.assert_array_equal(D[ctx],g._charts[ctx])
        M=base.state;Q=old_span([v.x for v in base._events],256);counts={}
        for ctx,rr in reads.items():
            n=0
            if ctx not in D or ctx not in T:
                denied(lambda:g.issue(ctx));counts[ctx]=0;continue
            plan=g.issue(ctx)
            for row in rr:
                s,_,x,p,ps,physical,recorded=row
                try:newp,_=qualified(mem,key(s,ctx))
                except (ValueError,AssertionError):newp=None
                if newp!=p:
                    denied(lambda:read(row,plan));continue
                y=x+D[ctx];y/=np.linalg.norm(y);q,rho=normalize(y,M,Q)
                if q is None:
                    denied(lambda:read(row,plan));continue
                expected=project_independent(transform(q,T[ctx]));got=read(row,plan)
                np.testing.assert_allclose(got,expected,rtol=0.,atol=1e-12);coords+=len(got);n+=1
                if initial:
                    np.testing.assert_allclose(got,recorded,rtol=0.,atol=1e-12);native_coords+=len(got)
            counts[ctx]=n
        return counts
    assert check_chart(True)=={'D':16,'E':16};prior=base.state.copy()
    for kind,s,ctx in (('unrelated_revision',anchors[0],'A'),('withdraw_D_geometry',paired[-1],'D'),('same_value_C_revision',paired[-2],'C'),('withdraw_A',paired[0],'A'),('held_E_revision',held[0],'E')):
        oldplan=g.issue('E') if 'E' in g._transforms and 'E' in g._charts else None
        beforeE=g._charts.get('E');beforeT=g._transforms.copy()
        if 'revision' in kind:
            body.write(report('obs-'+ctx+'-'+s,'red',s,truth[s,ctx],revision=1,place=PLACES[ctx]),expected_prior=0)
        else:
            _,ps=qualified(mem,key(s,ctx));body.revoke(ps[0])
        if oldplan is not None:denied(lambda:read(reads['E'][0],oldplan))
        mem=mem.refresh();r=g.refresh(mem)
        if oldplan is not None:denied(lambda:read(reads['E'][0],oldplan))
        if kind!='withdraw_A':
            np.testing.assert_array_equal(base.state,prior)
        else:
            rebuilt=np.zeros((256,32));history=[]
            for e in base._events:rebuilt,_=step(rebuilt,e.x,e.y,old_span(history,256),2);history.append(e.x)
            np.testing.assert_array_equal(base.state,rebuilt);prior=base.state
            assert all(v==1 for v in r['revoked'].values())
        if kind=='withdraw_D_geometry':
            assert r['revoked']=={'B':0,'C':0,'D':1,'E':0} and beforeT==g._transforms
            np.testing.assert_array_equal(beforeE,g._charts['E'])
        if kind=='same_value_C_revision':assert r['revoked']=={'B':0,'C':1,'D':0,'E':0}
        if kind=='held_E_revision':assert all(v==0 for v in r['revoked'].values())
        actions.append(dict(kind=kind,retained=r['retained'],revoked=r['revoked'],identified=r['identified'],read_counts=check_chart(),base_replayed=r['base']['replayed']))
    # Remove all B generator source proofs. D/E geometry stays stored but cannot authorize any composition.
    for p in tuple(g._pairs):
        if p.ctx!='B':continue
        _,ps=qualified(mem,key(p.source,'B'));body.revoke(ps[0]);mem=mem.refresh()
    r=g.refresh(mem);assert r['retained']['B']==0 and 'D' not in r['identified'] and 'E' not in r['identified']
    np.testing.assert_array_equal(base.state,prior)
    counts=check_chart();assert counts=={'D':0,'E':0}
    return dict(seed=seed,actual_calibration_pairs=32,native_prediction_coords=native_coords,retained_read_coords=coords,refusals=refusals,actions=actions,final=r,qualified=True,new_physical_ticks=0)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
