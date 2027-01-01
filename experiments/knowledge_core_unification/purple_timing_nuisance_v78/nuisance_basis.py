"""P78: detached timing contrast nuisance basis, never active native state."""
from __future__ import annotations
import argparse,base64,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
FIT=(0,1);CAL=(2,3);HELD=(4,5);RANK=2
TIMING=(('0AB','A0B'),('A0B','AB0'),('0BA','B0A'),('B0A','BA0'))
ORDER=(('0AB','0BA'),('A0B','B0A'),('AB0','BA0'))
def require(x,m):
    if not x:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def typed(x):
    b=base64.b64decode(x['b64'],validate=True);require(sha(b)==x['sha256'],'exact typed committed read bytes')
    v=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape'])
    require(v.shape==(516,)and v.dtype==np.float32 and np.isfinite(v).all(),'actual 516D FP32 read')
    return v.astype(np.float64)
def verify_packet(path):
    manifest=(path/'SHA256SUMS').read_bytes()
    for raw in manifest.decode().splitlines():
        h,p=raw.split('  ',1);q=(path/p).resolve()
        require(q.is_relative_to(path.resolve())and sha(q.read_bytes())==h,'exact immutable source experiment manifest')
    a=json.loads(gzip.decompress((path/'native_audit.json.gz').read_bytes()))['native']
    parts=sorted(path.glob('compact.json.gz.part*'));require(parts,'complete published compact parts')
    b=b''.join(p.read_bytes()for p in parts)
    c=json.loads(gzip.decompress(b));require(c['raw_sha']==a['raw_sha']and a['actual_panels']==84 and a['baseline_exact']==6 and a['language_training_ticks']==0 and a['release']is False,'complete exact audited source-only native controls')
    rows={}
    for p in c['panels']:
        if p['phase']!='extension':continue
        k=(p['group'],p['arm']);require(k not in rows,'unique source arm')
        require(p['owner_after']==a['observed_owner']and p['W_after']==c['W']and p['ledger_after']==c['ledger']and p['proof']['qualified']and p['path']['prep_ticks']==4,'recorded exact source owner/W/ledger/physical budget')
        r=p['scores'][0];v=typed(p['first_read'])if p['first_read']is not None else None
        require(r['position']==0 and r['prefix']==[] and r['full_vocabulary_count']==50257 and bool(r['eventful'])==(v is not None),'actual first read availability and fullscore receipt')
        rows[k]=dict(x=v,source=p['source_sha'],key=p['key'],read_sha=p['first_read']['sha256']if v is not None else None,score_sha=r['score_sha'],winner=r['raw_argmax']if v is not None else None,owner=p['owner_after'],motor=p['proof']['motor'],decoder=p['proof']['decoder'],rows=p['proof']['source_rows'])
    require(len(rows)==72,'frozen actual arm inventory')
    return dict(seed=a['seed'],owner=a['observed_owner'],raw_sha=a['raw_sha'],manifest_sha=sha(manifest),compact_sha=sha(b),rows=rows)
def delta(a,b,matched=True):
    if matched:require(all(a[k]==b[k]for k in ('source','key','owner','motor','decoder','rows')),'same raw source, owner, motor, decoder, admitted rows')
    if a['x']is None or b['x']is None:return None
    d=b['x']-a['x'];n=float(np.linalg.norm(d))
    if n<=1e-12:return None
    return d/n,n
def orientation(Q):
    Q=Q.copy()
    for j in range(Q.shape[1]):
        k=int(np.argmax(np.abs(Q[:,j])))
        if Q[k,j]<0:Q[:,j]*=-1
    return Q
def fit_basis(X):
    require(X.shape[0]>=RANK and X.shape[1]==516 and np.isfinite(X).all(),'fixed actual read contrast inventory')
    _,sv,V=np.linalg.svd(X,full_matrices=False)
    require(len(sv)>=RANK and sv[RANK-1]>max(1e-10,sv[0]*1e-6),'insufficient actual rank2 support')
    return orientation(V[:RANK].T),sv
def capture(d,Q):
    v=float(np.linalg.norm(Q.T@d)**2);require(-1e-10<=v<=1+1e-10,'orthonormal projection energy')
    return min(1.,max(0.,v))
def fit(data):
    rows=data['rows'];legit=[];deranged=[];receipts=[]
    for g in FIT:
        other=FIT[1-FIT.index(g)]
        for a,b in TIMING:
            x,y=rows[g,a],rows[g,b];z=rows[other,b]
            l,m=delta(x,y),delta(x,z,matched=False);require(l is not None and m is not None,'FIT actual timing or source-deranged availability/zero contrast failed')
            legit.append(l[0]);deranged.append(m[0]);receipts.append(dict(group=g,arms=[a,b],left_read_sha=x['read_sha'],right_read_sha=y['read_sha'],deranged_right_read_sha=z['read_sha']))
    Q,sv=fit_basis(np.stack(legit));D,sd=fit_basis(np.stack(deranged));seed=7801 if data['seed']==3669 else 7802
    R,_=np.linalg.qr(np.random.default_rng(seed).normal(size=(516,RANK)));R=orientation(R)
    for k in (Q,D,R):require(np.allclose(k.T@k,np.eye(RANK),atol=1e-12,rtol=0),'same rank2 orthonormal basis')
    return dict(bases={'timing':Q,'deranged':D,'random':R},receipts=receipts,timing_singular=sv.tolist(),deranged_singular=sd.tolist(),hashes={k:sha(np.asarray(v,dtype='<f8').tobytes())for k,v in [('timing',Q),('deranged',D),('random',R)]})
def evaluate(data,fit_result,groups):
    rows=data['rows'];bases=fit_result['bases'];out=[]
    for g in groups:
        record={'group':g,'timing':[],'order':[]}
        for kind,arms in [('timing',TIMING),('order',ORDER)]:
            for a,b in arms:
                x,y=rows[g,a],rows[g,b];d=delta(x,y)
                record[kind].append(dict(arms=[a,b],valid=d is not None,left_read_sha=x['read_sha'],right_read_sha=y['read_sha'],norm=d[1]if d else None,actual_score_distinct=x['score_sha']!=y['score_sha']if d else None,actual_winner_distinct=x['winner']!=y['winner']if d else None,
                    capture={k:capture(d[0],Q)for k,Q in bases.items()}if d else None))
        allvalid=all(p['valid']for arm in ('timing','order')for p in record[arm])
        if allvalid:
            timing={k:float(np.mean([r['capture'][k]for r in record['timing']]))for k in bases}
            residual={k:[1-r['capture'][k]for r in record['order']]for k in bases}
            record.update(timing_mean_capture=timing,order_mean_residual={k:float(np.mean(v))for k,v in residual.items()},order_min_residual={k:min(v)for k,v in residual.items()},order_false_removal_below_85={k:sum(x<.85 for x in v)for k,v in residual.items()},order_false_removal_below_60={k:sum(x<.60 for x in v)for k,v in residual.items()})
            reasons=[]
            if timing['timing']<.30:reasons.append('timing_capture_below_30')
            if timing['timing']-max(timing['random'],timing['deranged'])<.10:reasons.append('no_advantage_over_both_controls')
            if record['order_mean_residual']['timing']<.85:reasons.append('mean_order_residual_below_85')
            if record['order_min_residual']['timing']<.60:reasons.append('individual_order_residual_below_60')
        else:reasons=['actual_event_or_nonzero_contrast_unavailable']
        record.update(qualified=not reasons,reasons=reasons)
        out.append(record)
    return out
def run(a,b):
    require((a['seed'],b['seed'])==(3669,6101)and a['owner']!=b['owner'],'independent initialized source owners')
    require(all(a['rows'][k]['source']==b['rows'][k]['source']for k in a['rows']),'same fixed source cohort across owner')
    results=[]
    for fit_data,other in ((a,b),(b,a)):
        try:fr=fit(fit_data)
        except RuntimeError as e:
            results.append(dict(fit_seed=fit_data['seed'],eval_seed=other['seed'],fit_qualified=False,reason=str(e),qualified=False));continue
        cross_cal=evaluate(other,fr,CAL);cross_held=evaluate(other,fr,HELD)
        own_cal=evaluate(fit_data,fr,CAL);own_held=evaluate(fit_data,fr,HELD)
        results.append(dict(fit_seed=fit_data['seed'],eval_seed=other['seed'],fit_qualified=True,fit_receipts=fr['receipts'],fit_basis_sha=fr['hashes'],fit_singular=fr['timing_singular'],deranged_singular=fr['deranged_singular'],cross_cal=cross_cal,cross_held=cross_held,in_owner_cal_descriptive=own_cal,in_owner_held_descriptive=own_held,qualified=all(x['qualified']for x in cross_cal)))
    return dict(inputs=[{k:v for k,v in x.items()if k!='rows'}for x in (a,b)],fixed_rank=RANK,fit_groups=list(FIT),cal_groups=list(CAL),held_groups=list(HELD),cross_owner_primary=results,both_directions_cal_qualified=len(results)==2 and all(r['qualified']for r in results),release=False,scope='detached contrast-energy nuisance geometry; unprojected actual fullscore and winners observational only; no projected scores, runtime, old/new correctness or W claim')
def main():
 p=argparse.ArgumentParser();p.add_argument('p61',type=Path);p.add_argument('p72',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(verify_packet(a.p61),verify_packet(a.p72)),sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
