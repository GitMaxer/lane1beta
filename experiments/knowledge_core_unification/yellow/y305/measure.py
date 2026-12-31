"""Actual Y280 source-qualified historical paired projected reads and lifecycle."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y286.measure import reject
from ..y268.audit import decode
from ..y276.bank import canonical,digest
from ..y280.receipts import paired
from ..y294.batch import BatchArchive
from ..y297.chart import Chart
from .gateway import Gateway
def run(d):
    rows,checks=paired(d);c=d['capture'];seed=c['seed'];assert not checks['refused']
    w=world(seed+20000,36);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert c['memory256']==m.generation and c['memory512']==large.generation
    W=decode(c['encoder']);pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for v in rows:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1]
        idx=np.array(v['event_ticks'])-1
        v['raw']=(decode(b['raw'])[idx].astype(float)-decode(a['raw'])[idx].astype(float))/2
    fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit));base_names=names[:4];new_names=names[4:]
    def observed(s,part):
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,key);assert (p,pins)==qualified(large,key);raws=[];receipt=[]
        for r in sorted([q for q in fit if q['source']==s],key=lambda r:r['gain']):
            a=pairs['fit',s,r['gain']];assert all(canonical(v['pins'])==canonical(pins) for v in a.values())
            raws.append(r['raw'][:3] if part=='early' else r['raw'][3:])
            receipt.append([r['gain'],[(k,v['raw']['sha256'],v['vectors']['sha256'],v['winners']) for k,v in sorted(a.items())]])
        physical=digest(canonical([c['owner_pin'],c['encoder']['sha256'],s,part,receipt]))
        return key,p,pins,physical,np.vstack(raws)
    early=[observed(s,'early') for s in base_names];innov=[observed(s,'fourth') for s in new_names]
    chart=Chart(m,c['owner_pin'],'observed-target-event4',early)
    for k,p,pins,physical,x in innov:chart.admit(k,0,p,pins,physical,x,expected_root=chart.root)
    archive=BatchArchive(m,c['owner_pin'],c['encoder']['sha256']);evalrows=[r for r in rows if r['split'] in ('gaincal','held')]
    ops=[];keyrows={}
    for v in evalrows:
        s=v['source'];key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,key);assert (p,pins)==qualified(large,key)
        a=pairs[v['split'],s,v['gain']];records=[]
        for sign,r in sorted(a.items()):
            assert canonical(pins)==canonical(r['pins'])
            meta=dict(owner=c['owner_pin'],source=s,encoder=c['encoder']['sha256'],clock=c['clock'],split=v['split'],cue=r['cue'],gains=r['gains'],sign=sign,pins=r['pins'])
            physical=digest(canonical([meta,r['raw']['sha256'],r['vectors']['sha256'],r['winners']]))
            records.append((meta,decode(r['raw']),decode(r['vectors']),np.array(r['winners'],dtype='u1'),physical))
        ops.append((key,0,p,pins,records));keyrows[key]=v
    ids=archive.admit_many(ops,expected_root=archive.root)['records'];req=[];raw=[];native=[]
    for k,v in keyrows.items():
        for i,t in enumerate(v['event_ticks']):
            req.append((k,*ids[k],t-1));raw.append(v['raw'][i]);native.append(v['z'][i])
    x=np.stack(raw);expected=x@W.astype(float);native=np.stack(native)
    def gateway():return Gateway(archive,archive.issue(),chart,chart.compile(expected_root=chart.root),early,W)
    g=gateway();ticket=g.prepare(req,2e-6);r=g.read(ticket);assert not r.new_fact_authority and not r.values.flags.writeable
    err=float(np.max(abs(r.values-expected)));nativeerr=float(np.max(abs(r.values-native)));assert err<=2e-6
    wrong=req[0];bad=reject(lambda:g.prepare([(wrong[0],wrong[2],wrong[1],wrong[3])],2e-6))
    # Reference tick1 is raw/silent without matched true zonal event.
    bad+=reject(lambda:g.prepare([(*wrong[:3],0)],2e-6))
    # Unrelated source withdrawal changes HKB epoch, not either physical authority root.
    outside=next(s for s in w.states if s not in names and s not in {k[5] for k in keyrows});r0=(archive.root,chart.root)
    body.revoke(w.receipts[outside][0]);m=m.refresh();archive.refresh(m);chart.refresh(m)
    assert (archive.root,chart.root)==r0
    bad+=reject(lambda:g.read(ticket));g2=gateway();t2=g2.prepare(req,2e-6);v2=g2.read(t2);np.testing.assert_array_equal(v2.values,r.values)
    # Withdraw one evaluation (archive) source, leaving chart root unchanged.
    removed=req[0][0];body.revoke(w.receipts[removed[5]][0]);m=m.refresh();assert archive.refresh(m)['revoked']==1;assert chart.refresh(m)['revoked']==0
    assert chart.root==r0[1];bad+=reject(lambda:g2.read(t2));g3=gateway();bad+=reject(lambda:g3.prepare([req[0]],2e-6));keep=np.array([v[0]!=removed for v in req])
    req2=[v for v,k in zip(req,keep,strict=True) if k];t3=g3.prepare(req2,2e-6);v3=g3.read(t3);np.testing.assert_allclose(v3.values,v2.values[keep],rtol=1e-9,atol=1e-12)
    # Withdraw actual innovation witness; old chart authority invalid, earlier base preserved.
    body.revoke(w.receipts[new_names[0]][0]);m=m.refresh();assert archive.refresh(m)['revoked']==0;assert chart.refresh(m)['revoked']==1
    bad+=reject(lambda:g3.read(t3));g4=gateway();t4=g4.prepare(req2,2e-6);v4=g4.read(t4)
    np.testing.assert_array_equal(t3.inner.base,t4.inner.base);after=float(np.max(abs(v4.values-expected[keep])));assert after<=2e-6
    # Loss of independently witnessed base prevents any new chart-projected read.
    body.revoke(w.receipts[base_names[0]][0]);m=m.refresh();archive.refresh(m);assert not chart.refresh(m)['base_valid']
    bad+=reject(lambda:g4.read(t4));bad+=reject(gateway)
    return dict(seed=seed,checks=checks,archive_sources=16,actual_pair_event_rows=len(x),coords=expected.size,certified=int(np.count_nonzero(r.assigned_ranks)),fallback=int(np.count_nonzero(r.assigned_ranks==0)),max_fp64_delta=err,max_recorded_native_delta=nativeerr,unrelated_bitwise=expected.size,withdrawal_preserved_coords=int(expected[keep].size),retained_base_coords=t4.inner.base.size,after_chart_withdrawal_delta=after,stale_rejections=bad)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
