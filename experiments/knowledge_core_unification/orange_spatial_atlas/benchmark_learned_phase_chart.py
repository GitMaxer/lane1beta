"""A90 cold portable learned C from A89 actual calibrated spectra.
Observed HAPT source features, full independent held pair kernel,
numerical modality replacement only (not real physical intervention).
"""
import argparse,json,subprocess,tempfile,sys,hashlib
from pathlib import Path
import numpy as np
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA,pairs,rawdist
from .benchmark_prefix_forecast_atlas import features
from .benchmark_sparse_spectrum_atlas import ACC,GYRO
from .learned_phase_chart import LearnedPhaseChart,PhaseObservation
def refuse(fn):
    try:fn()
    except ValueError:return 1
    raise AssertionError('unsafe acceptance')
def cold(bundle):
    chart=LearnedPhaseChart.parse(bytes.fromhex(bundle['chart']))
    out=[]
    for row in bundle['obs']:
        obs=PhaseObservation.from_values(row['identity'],0,HAPT_SHA,row['coordinates']);point=chart.encode(obs);out.append(point.payload.hex())
    return out
def run(row,records,users):
    seed=row['seed'];rng=np.random.default_rng(seed)
    F=[features(e,np.random.default_rng(seed+151))for u,a,e in records]
    raw=np.stack([np.r_[r['first'][:7],r['first'][28:40]]for r in F]);Y=np.stack([r['target']for r in F]);u=np.array([u for u,a,e in records]);p=rng.permutation(users)
    fit,cal,held=[np.flatnonzero(np.isin(u,z))for z in (p[:12],p[12:19],p[19:])]
    f,c,h=[pairs(z,u,rng,limit=1536)for z in (fit,cal,held)]
    scale=float(np.median(rawdist(Y[f[0]],Y[f[1]])));target=np.exp(-rawdist(Y[h[0]],Y[h[1]])/scale)
    manifest=dict(archive=HAPT_SHA,seed=seed,fit=[records[i][2]['source']for i in fit],cal=[records[i][2]['source']for i in cal],fit_pairs=[f[0].tolist(),f[1].tolist()],cal_pairs=[c[0].tolist(),c[1].tolist()],feature='early_1s_first19_v1',target='future_scaled_70_80_95_105_pair_rbf')
    calpin=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    results=[]
    for mode in ('dense',row['selected']):
        learned=next(x for x in row['rows']if x['mode']==mode);chart=LearnedPhaseChart.from_model(HAPT_SHA,calpin,mode,seed,learned['model'])
        assert LearnedPhaseChart.parse(chart.wire())==chart
        obs={int(i):PhaseObservation.from_values(records[i][2]['source'],0,HAPT_SHA,raw[i])for i in held}
        points={i:chart.encode(o)for i,o in obs.items()}
        P=np.stack([points[int(i)].values for i in h[0]]);Q=np.stack([points[int(i)].values for i in h[1]])
        kernel=np.sum(P*Q,axis=1);err=float(np.sqrt(np.mean((kernel-target)**2)))
        protected=repairs=stale=0
        for i,j in zip(held,np.roll(held,1)):
            a=obs[int(i)];b=points[int(i)]
            for group in (ACC,GYRO):
                value=a.values.copy();value[list(group)]=obs[int(j)].values[list(group)]
                new=PhaseObservation.from_values(a.identity,1,HAPT_SHA,value)
                z,affected=chart.revise(b,a,new);assert chart.verify(z,new)
                keep=np.ones(64,bool)
                for k in affected:keep[2*k:2*k+2]=False
                assert z.values[keep].tobytes()==b.values[keep].tobytes();protected+=int(keep.sum())
                restored=PhaseObservation.from_values(a.identity,2,HAPT_SHA,a.values)
                rr,_=chart.revise(z,new,restored);assert rr.payload==b.payload;repairs+=1
                stale+=refuse(lambda:chart.verify(b,new))
        bundle=dict(chart=chart.wire().hex(),obs=[dict(identity=o.identity,coordinates=o.values.tolist())for o in obs.values()])
        with tempfile.TemporaryDirectory()as d:
            path=Path(d)/'cold.json';path.write_text(json.dumps(bundle))
            result=json.loads(subprocess.check_output([sys.executable,'-m',__package__+'.benchmark_learned_phase_chart','--cold',str(path)],text=True))
            assert result==[points[i].payload.hex()for i in obs]
        results.append(dict(mode=mode,chart_bytes=len(chart.wire()),wire_held=err,original_held=learned['held'],delta=err-learned['held'],max_norm_error=float(np.max(abs(np.linalg.norm(P,axis=1)-1))),protected_real_coordinates=protected,exact_repairs=repairs,stale_refused=stale,cold_points=len(obs),pairs=len(h[0]),chart_pin=chart.chart_pin))
    return dict(seed=seed,results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path);p.add_argument('--cold',type=Path);a=p.parse_args()
    if a.cold:print(json.dumps(cold(json.loads(a.cold.read_text()))));sys.exit(0)
    events,users=load(a.hapt);records=[(u,k,events[u,k])for u in users for k in PHRASES if len(events[u,k]['motion'])>=110];out=[]
    for row in json.loads(Path(__file__).with_name('A89_RESULTS.json').read_text())['rows']:
        out.append(run(row,records,users));print(out[-1],flush=True)
        Path(__file__).with_name('A90_RESULTS.json').write_text(json.dumps(dict(scope='Actual A89 learned sparse harmonic charts in canonical portable wire, held future sensor pair kernel, FP32 normalization & weights, exact local numerical modality mutation/restore, cold geometry parity; independent source authority not claimed',archive=HAPT_SHA,source='https://doi.org/10.24432/C54G7M',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
