"""Prospective actual source-trained phase projection, frozen after CAL.

One disposable calibration owner executes one ordinary native teacher wave;
only actual teacher read vectors and physical ONSET/continuation flags from
source-disjoint groups enter projector fit. Free held rows are never read by
the projector fitting code. Then recreate exact pristine native owner and
train with complementary projected read+transpose credit. Report actual
full-vocab generation and dose. This is a separate engineering candidate,
not installing an unqualified matrix into production.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..blue_wave17_native_policy import native_profiles
from ..blue_wave17_content_credit.audit import observing
from .learned import learn,metrics,random_projectors
from .projection import scoped

SEEDS=(11261,11273)

def req(ok,msg):
 if not ok:raise RuntimeError(msg)

def calibrate(seed,assets,outdir):
    outdir.mkdir(parents=True,exist_ok=True);raw=outdir/'calibration_native.json';trace=outdir/'calibration_trace.jsonl'
    with observing(trace):native_profiles.run(seed,assets,raw,('stock',),1,profile='fullwindow_bank')
    native=json.loads(raw.read_text());req(native['status']=='complete','calibration native failure')
    rows=[];expected=[];idx=0
    for line in trace.read_text().splitlines():
        r=json.loads(line)
        if r['kind']=='train_begin':
            expected=[];idx=0
            for pair in r['pairs']:
                group=tuple(pair['stimulus']);expected.extend(((group,True),(group,False)))
        elif r['kind']=='teacher':
            req(idx<len(expected),'teacher receipt cardinality');g,phase=expected[idx];idx+=1;req(r['onset']==phase,'actual phase mismatch')
            if r['eventful']:rows.append(dict(group=g,phase=phase,read=r['read']))
        elif r['kind']=='train_end':req(idx==len(expected),'teacher scope mismatch')
        # Never inspect/free labels, output, scores or held rows for fitting.
    groups=sorted({r['group']for r in rows},key=lambda g:sha256(str(g).encode()).hexdigest());req(len(groups)==6,'six observed source groups');fit=set(groups[:3]);cal=set(groups[3:]);arr=lambda group,phase:np.asarray([r['read']for r in rows if r['group']in group and r['phase']is phase],float)
    a,b=arr(fit,True),arr(fit,False);c,d=arr(cal,True),arr(cal,False);req(min(len(a),len(b),len(c),len(d))>=2,'insufficient actual phase read')
    ps=learn(a,b);m=metrics(c,d,ps);controls=[metrics(c,d,random_projectors(seed+i))for i in (101,103,107,109,113)];baseline=float(np.median([r['joint_energy']for r in controls]));qualified=bool(m['onset_energy']>=.6 and m['stop_energy']>=.6 and m['joint_energy']>=baseline+.05 and m['cross_phase_max']<1e-8)
    np.savez_compressed(outdir/'projection.npz',*[p for p in ps]);receipt=dict(seed=seed,pristine=native['pristine'],qualified=qualified,fit_groups=[list(g)for g in groups[:3]],cal_groups=[list(g)for g in groups[3:]],fit_rows=[len(a),len(b)],cal_rows=[len(c),len(d)],fit=metrics(a,b,ps),cal=m,control_median=baseline,controls=controls,projection_sha256=sha256((outdir/'projection.npz').read_bytes()).hexdigest(),calibration_trace_sha256=sha256(trace.read_bytes()).hexdigest(),calibration_native_ticks=native['arms']['stock']['train_ticks']+native['arms']['stock']['pre']['physical_ticks']+native['arms']['stock']['post']['physical_ticks'])
    (outdir/'calibration_receipt.json').write_text(json.dumps(receipt,indent=2));return receipt

def run(seed,assets,outdir,mode='phase_learned'):
    r=json.loads((outdir/'calibration_receipt.json').read_text());req(r['seed']==seed and r['qualified'],'independent physical CAL gate refused');f=outdir/'projection.npz';req(sha256(f.read_bytes()).hexdigest()==r['projection_sha256'],'projection file changed');z=np.load(f);ps=tuple(z[k]for k in sorted(z.files));receipts=[]
    with scoped(mode,seed+291,receipts,projectors=ps if mode=='phase_learned'else None):native_profiles.run(seed,assets,outdir/(mode+'.json'),('stock',),3,profile='fullwindow_bank')
    result=json.loads((outdir/(mode+'.json')).read_text());req(result['pristine']==r['pristine'],'different initial native owner');(outdir/(mode+'.projection.json')).write_text(json.dumps(dict(seed=seed,mode=mode,projection_sha256=r['projection_sha256'],pristine_match=True,observations=receipts),indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--outdir',type=Path,required=True);p.add_argument('--mode',choices=('calibrate','phase_learned','phase_split','shared_half','source_sham','stock'),required=True);a=p.parse_args()
 if a.mode=='calibrate':calibrate(a.seed,a.assets,a.outdir)
 else:run(a.seed,a.assets,a.outdir,a.mode)
