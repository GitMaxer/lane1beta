"""Fresh detached exact BPE occurrence source laws, synthetic per-token vectors.
No native owner, no actual native input vector captured here.
"""
import argparse,gzip,json,re,dataclasses,base64
from pathlib import Path
from collections import Counter
import numpy as np
from crossed_panel import pilot_inventory
from salience_v9 import *
from salience_marker_v9 import MarkerSalienceV9,PooledMarkerSalienceV9
from salience_fixture_v9 import Fixture,ASSETS
WORLDS=((3991,'informative'),(4001,'informative'),(4003,'informative'),(4013,'weak_ref'),(4019,'weak_mass'),(4021,'aliased_short'))
POLICIES=(SalienceV9,MarkerSalienceV9,PooledMarkerSalienceV9)
NAMES={'Clara':'Julia','Oscar':'Ralph','Cora':'Judy','Diana':'Marta','Felix':'Simon','Dina':'Mary','Nora':'Sarah','Harry':'David','Nina':'Sally'}
def fresh_rows(world):
    offset=12*(world+1);out=[]
    for src in pilot_inventory('A'):
        raw=src.raw
        raw=re.sub(rb'R([0-9]{2})',lambda m:f'R{int(m.group(1))+offset:02d}'.encode(),raw)
        for a,b in NAMES.items():raw=raw.replace(a.encode(),b.encode())
        # Exact new measured values and category literals, not teacher response.
        raw=raw.replace(b'mass 3 ',b'mass 4 ').replace(b'mass 7 ',b'mass 8 ').replace(b'mass 9 ',b'mass 12 ')
        raw=raw.replace(b'metal',b'glass').replace(b'wood',b'paper').replace(b'cloth',b'stone').replace(b'smooth',b'matte').replace(b'rough',b'glossy')
        out.append(dataclasses.replace(src,source_id='v9-'+sha(raw)[:32],raw=raw))
    assert len({s.raw for s in out})==72
    return tuple(out)
def fixture_record(w):
    return dict(source=w.source_id,raw=w.raw.decode(),split=w.split,revision=w.revision,evidence=w.evidence,provider=w.provider_sha,owner=w.owner_sha,token_ids=w.token_ids,
                pieces_b64=[base64.b64encode(p).decode()for p in w.pieces],retained=w.retained,vectors_b64=base64.b64encode(w.vector_bytes).decode(),
                weights_b64=base64.b64encode(w.weight_bytes).decode(),base_analog_b64=base64.b64encode(w.base_analog_bytes).decode(),receipt_sha=w.digest)
def compact_proposal(p):
    return {k:v for k,v in dataclasses.asdict(p).items()if not isinstance(v,bytes)}|{'weights_sha':sha(p.weight_bytes),'analog_sha':sha(p.analog_bytes),
            'sham_weights_sha':sha(p.weight_sham_bytes),'sham_analog_sha':sha(p.weight_sham_analog_bytes),'angle_sham_sha':sha(p.angle_sham_analog_bytes)}
def audit_policy(cls,rows,seed):
    m=cls(Config(enabled=True,seed=seed))
    for w in rows:
        if w.split in ('fit','cal'):m.observe(w)
    r=m.fit();snap=m.snapshot();assert m.verify_snapshot(snap)
    # Explicit fixed control, adaptive runtime, and best FIT-objective failed candidate detached.
    fitpairs=m._pairs('fit');calpairs=m._pairs('cal')
    fit=[w for w in rows if w.split=='fit'];cal=[w for w in rows if w.split=='cal'];held=[w for w in rows if w.split=='heldout']
    # Pair diagnostic on independent held group; use a read-only matcher with held split, not fit.
    matcher=cls(Config(enabled=True,seed=seed));matcher._rows=held
    hp=matcher._pairs('heldout')
    best=max(r['report']['fit_trials'],key=lambda x:(x['score'],-x['fraction'],-x['share']))
    metrics={};receipts=[];counts=Counter();errors=[]
    for mode in ('fixed','adaptive','detached_best_fit_objective'):
        ps={}
        for w in rows:
            p=m._pair(w,best['fraction'],best['share'],'detached_failed_fit')if mode=='detached_best_fit_objective'else m.propose(w,mode)
            ps[w.source_id]=p;counts[mode+':'+w.split+':'+p.status]+=1
            if p.status=='bounded_source_salience':
                assert abs(float(p.weights.sum()-w.weights.sum()))<1e-8 and abs(float(p.weight_sham.sum()-w.weights.sum()))<1e-8
                errors.append(dict(total_weight_error=max(abs(float(p.weights.sum()-w.weights.sum())),abs(float(p.weight_sham.sum()-w.weights.sum()))),
                    transfer_error=abs(float(np.abs(p.weights-w.weights).sum()-np.abs(p.weight_sham-w.weights).sum())),
                    unit_norm_error=max(abs(float(np.linalg.norm(p.analog))-1),abs(float(np.linalg.norm(p.weight_sham_analog))-1),abs(float(np.linalg.norm(p.angle_sham_analog))-1)),
                    exact_angle_sham_error=abs(p.candidate_angle-p.angle_sham_angle),weight_sham_angle_difference=abs(p.candidate_angle-p.weight_sham_angle),
                    radial_change=max(abs(p.candidate_radial_ratio-1),abs(p.weight_sham_radial_ratio-1))))
            else:assert p.weight_bytes==w.weight_bytes and p.analog_bytes==w.base_analog_bytes
            receipts.append(dict(source=w.source_id,split=w.split,mode=mode,proposal=compact_proposal(p)))
        metrics[mode]=dict(fit=m._metrics('fit',fitpairs,ps),cal=m._metrics('cal',calpairs,ps),held=m._metrics('heldout',hp,ps))
    summary=dict(policy=cls.__name__,fit=r['report'],selected=m._model,best_fit_objective=(best['fraction'],best['share']),
                 metrics=metrics,status=dict(counts),proposal_count=len(receipts),dose_errors={k:max(e[k]for e in errors)for k in errors[0]}if errors else{},
                 snapshot_sha=snap['sha256'],snapshot_verified=True)
    return summary,dict(summary=summary,snapshot=snap,receipts=receipts)

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--full',type=Path,required=True);a=p.parse_args()
    worlds=[];full=[]
    for i,(seed,law) in enumerate(WORLDS):
        f=Fixture(a.repo,a.assets,seed,law);sources=fresh_rows(i);rows=[f.receipt(s)for s in sources]
        summary=[];details=[]
        for cls in POLICIES:
            r,s=audit_policy(cls,rows,seed);summary.append(r);details.append(s)
            h=r['metrics']['detached_best_fit_objective']['held']['factors']
            print(seed,law,cls.__name__,'qualified',r['fit']['qualified'],'best FIT objective',r['best_fit_objective'],
                  'held target gains',[round(h[k]['means'].get('candidate',0)-h[k]['means'].get('stock',0),6)for k in TARGET_FACTORS],flush=True)
        worlds.append(dict(seed=seed,law=law,sources=len(rows),provider_sha=f.provider_sha,policies=summary))
        full.append(dict(seed=seed,law=law,token_inputs=[fixture_record(w)for w in rows],policies=details))
    scope='detached exact GPT2 source occurrence fixtures; all token vectors synthetic; no native owner/event/read/write or learning claim'
    a.out.write_text(json.dumps({'scope':scope,'asset_sha':ASSETS,'worlds':worlds},sort_keys=True,indent=2)+'\n')
    a.full.write_bytes(gzip.compress(canon({'scope':scope,'worlds':full}),mtime=0))
if __name__=='__main__':main()
