import argparse,json,copy
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from experiments.knowledge_core_unification.hkb.bound_world import report
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from .receipt import unpack
from ..y350.relation import world,key,centered,CONTEXT,PLACES
from ..y370.store import Store
from ..y371.gateway import FactorComposition
from ..y379.route import StrictRoute
from .gateway import Gateway,receipt_pin
def revalidate_current(mem, manifest, arm):
    """Explicit detached rebind; the old byte generation is never asserted.

    Compare both widths' currently recovered factual proof/field with ALL
    archived source proofs and independent address vectors, exact captured
    teachers, then independently reconstruct baseline M and held predictions
    from the archived basal arrays. No generation check is simply bypassed.
    """
    from hashlib import sha256
    from experiments.knowledge_core_unification.hkb.joint import factual
    from experiments.knowledge_core_unification.hkb.superposition import _probe
    from ..y338.gateway import target
    from ..y332.geometry import old_span
    from ..y334.secant import step
    from ..y343.normalize import normalize
    from ..y344.project import project
    from ..y339.relation import transform
    seed=manifest['seed'];body=mem.owner;large=HKB.acquire(body,('sense',),width=512,seed=seed)
    names=set(manifest['anchors'])|set(manifest['subjects'])
    proof_count=0;labels={}
    for ctx,source_map in manifest['truth'].items():
        wanted=names if ctx=='A' else set(manifest['subjects'])
        if set(source_map)!=wanted:raise ValueError('incomplete archived source manifold')
        for source,v in source_map.items():
            k=key(source,ctx);p,ps=qualified(mem,k);lp,lps=qualified(large,k)
            if tuple(v['key'])!=k or p!=v['proof'] or canonical(ps)!=canonical(v['pins']) or (p,canonical(ps))!=(lp,canonical(lps)):
                raise ValueError('archived source proof differs from current owner')
            h=sha256(b'Y313-address-v1\0'+canonical([tuple(k),None])).digest()
            addr=(2*np.unpackbits(np.frombuffer(h,dtype='u1'),bitorder='little')[:64].astype(float)-1)/8.
            np.testing.assert_array_equal(addr,v['address']);labels[(source,ctx)]=target(factual(body,_probe(k)).paired);proof_count+=1
    if set(manifest['truth'])!=set(CONTEXT):raise ValueError('incomplete archived contexts')
    def observed(r):
        source,ctx=r['source'],r['context'];k=key(source,ctx);p,ps=qualified(mem,k)
        if p!=r['proof'] or canonical(ps)!=canonical(r['pins']):raise ValueError('archived observation stale')
        z=r['rows'][r['first']];u=centered(unpack(z['lanes']['basal']),seed,'factor',ctx)
        if u is None or z['current_events']<=0:raise ValueError('archived physical cue missing')
        return u,labels[source,ctx]
    M=np.zeros((256,32));history=[]
    for r in arm['trainA']:
        x,y=observed(r)
        np.testing.assert_array_equal(y,r['write']['teacher'])
        M,_=step(M,x,y,old_span(history,256),2);history.append(x)
    # The archived original M is a float64 receipt; use the existing typed
    # codec only for current raw f32/i32 lanes, independently read f64 here.
    import base64
    def fp64(o,shape):
        if o['dtype']!='<f8' or tuple(o['shape'])!=shape:raise ValueError('archived f64 shape')
        data=base64.b64decode(o['base64'],validate=True)
        if len(data)!=8*int(np.prod(shape)) or digest(data)!=o['sha256']:raise ValueError('archived f64 checksum')
        a=np.frombuffer(data,dtype='<f8').reshape(shape)
        if not np.isfinite(a).all():raise ValueError('nonfinite archived f64')
        return a
    archived=fp64(arm['operator'],(256,32));np.testing.assert_allclose(M,archived,atol=1e-12,rtol=0.)
    operator_delta=float(np.max(abs(M-archived)));Q=old_span(history,256);pred_delta=0.;nread=0
    for ctx,rr in arm['other'].items():
        for r in rr:
            _,y=observed(r)
            if ctx in ('B','C'):np.testing.assert_array_equal(y,r['pair'])
            elif r['pair'] is not None:raise ValueError('geometry-only context teacher')
    for r in arm['read']:
        x,_=observed(r);ctx=r['context']
        if ctx=='A':y=x@M
        else:
            z=x+fp64(arm['charts'][ctx],(256,));z=z/np.linalg.norm(z)
            v,_=normalize(z,M,Q)
            if v is None:raise ValueError('unsupported archived context geometry')
            y=project(transform(v,arm['transforms'][ctx]))
        ref=np.asarray(r['predictions']['native'],dtype=float);np.testing.assert_allclose(y,ref,atol=1e-12,rtol=0.)
        pred_delta=max(pred_delta,float(np.max(abs(y-ref))));nread+=len(y)
    return dict(archived_generation=manifest['memory256'],current_generation=mem.generation,
                archived_512=manifest['memory512'],current_512=large.generation,
                source_proofs=proof_count,operator_coordinates=M.size,operator_max_error=operator_delta,
                historical_prediction_coordinates=nread,historical_prediction_max_error=pred_delta,
                native_ticks=0,runtime_authority=False)

def evaluate(raw,*,expected_archive_sha,revalidate=False):
    # The committed original archive manifest is an independent receipt.
    if type(raw) is not bytes or digest(raw)!=expected_archive_sha:raise ValueError('historical archive pin mismatch')
    doc=json.loads(raw)
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,_,anchors,subjects,_,truth=world(seed);mem=HKB.acquire(body,('sense',),width=256,seed=seed);ac=c['arms']['factor']
    migration=None
    if revalidate:migration=revalidate_current(mem,m,ac)
    elif mem.generation!=m['memory256']:raise ValueError('historical HKB generation differs: explicit revalidation required')
    base=Store(mem,m['owner']+':factor')
    paired=m['groups']['paired'];held=m['groups']['held'];features={k:{} for k in CONTEXT};pins={k:{} for k in features};source={s:[] for s in subjects};contexts={k:[] for k in CONTEXT}
    def observed(r):
        s,ctx=r['source'],r['context'];k=key(s,ctx);p,ps=qualified(mem,k);assert p==r['proof'] and canonical(ps)==canonical(r['pins'])
        z=r['rows'][r['first']];assert np.any(unpack(z['sources'])>=0);x=centered(unpack(z['lanes']['basal']),seed,'factor',ctx)
        physical=digest(canonical([base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
        return s,ctx,k,p,ps,z,x,physical
    for r in ac['trainA']:
        s,ctx,k,p,ps,z,x,physical=observed(r);base.admit(k,p,ps,z['tick'],physical,x,expected_root=base.root)
        features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical);source[s].append(r['ids']);contexts[ctx].append(r['ids'])
    for ctx,rr in ac['other'].items():
        for r in rr:
            s,ctx,k,p,ps,z,x,physical=observed(r);features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical);contexts[ctx].append(r['ids'])
    chart=FactorComposition(mem,base)
    for ctx in ('B','C','D','E'):
        for s in paired:
            ap,aps=qualified(mem,key(s,'A'));bp,bps=qualified(mem,key(s,ctx))
            chart.admit(s,ctx,ap,bp,aps,bps,digest(canonical([pins['A'][s],pins[ctx][s]])),features['A'][s],features[ctx][s],expected_root=chart.root)
    route=StrictRoute(mem,source,contexts);g=Gateway(route,chart,seed);rows=[];expected=[]
    for r in ac['read']:
        s,ctx,k,p,ps,z,x,physical=observed(r)
        # Strip expected source/context keys and all recorded read predictions.
        rows.append({j:r[j] for j in ('ids','proof','pins','rows','first')})
        if ctx=='A':expected.append(base.predict(k,x,base.issue()))
        else:expected.append(chart.predict(s,ctx,x,chart.issue(ctx),capture_proof=p,capture_pins=ps,physical_pin=physical))
    pins0=tuple(receipt_pin(r) for r in rows)
    B=g.read_many(rows,expected_receipt_pins=pins0);np.testing.assert_allclose(B,expected,atol=1e-12,rtol=0.);diff=float(np.max(abs(B-expected)));refused=0
    def deny(f):
        nonlocal refused
        try:f()
        except (ValueError,AssertionError):refused+=1;return
        raise AssertionError('invalid route/receipt accepted')
    wrong={**rows[0],'ids':rows[-1]['ids']};deny(lambda:g.read_many([*rows,wrong],expected_receipt_pins=(*pins0,receipt_pin(wrong))))
    unknown={**rows[0],'ids':[1,2,3]};deny(lambda:g.read_many([*rows,unknown],expected_receipt_pins=(*pins0,receipt_pin(unknown))))
    corrupt=copy.deepcopy(rows[0]);corrupt['rows'][corrupt['first']]['lanes']['basal']['sha256']='bad';deny(lambda:g.read_many([*rows,corrupt],expected_receipt_pins=(*pins0,receipt_pin(corrupt))))
    s=held[0];idx=next(i for i,r in enumerate(ac['read']) if r['source']==s and r['context']=='E')
    prior=base.state;body.write(report('obs-E-'+s,'red',s,truth[s,'E'],revision=1,place=PLACES['E']),expected_prior=0)
    deny(lambda:g.read_many(rows,expected_receipt_pins=pins0));mem=mem.refresh();a=route.refresh(mem);b=chart.refresh(mem)
    assert a['removed_targets']==1 and sum(b['revoked'].values())==0;np.testing.assert_array_equal(base.state,prior)
    deny(lambda:g.read_many(rows,expected_receipt_pins=pins0));bad=[i for i,r in enumerate(ac['read']) if r['source']==s and r['context']=='E'];assert idx in bad and len(bad)==2
    keep=[i for i in range(len(rows)) if i not in bad];out=g.read_many([rows[i] for i in keep],expected_receipt_pins=[pins0[i] for i in keep]);np.testing.assert_array_equal(out,B[keep])
    result=dict(seed=seed,held=80,coordinates=B.size,retained_coordinates=out.size,max_reference_difference=diff,refusals=refused,qualified=True,new_physical_ticks=0)
    if migration is not None:result['historical_revalidation']=migration
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--revalidate-current-generation',action='store_true');a=p.parse_args()
    res=[]
    for f in a.paths:
        raw=f.read_bytes();seed=json.loads(raw)['capture']['manifest']['seed']
        if type(seed) is not int or seed not in (23801,23803,23807):raise ValueError('unregistered archive owner')
        manifest=json.loads((Path(__file__).resolve().parent.parent/'y350'/f'seed{seed}.manifest.json').read_text())
        res.append(evaluate(raw,expected_archive_sha=manifest['raw_sha256'],revalidate=a.revalidate_current_generation))
    print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
