"""A98 portable actual fitted A93 spherical chart, measured WISDM
direction witnesses, numerical mixtures, explicit rotated candidate.
Cold process exact geometry; no observation truth certification.
"""
import argparse,json,subprocess,tempfile,sys
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .benchmark_wisdm_gravity_transport import load,PIN
from .spherical_atlas import SphericalBand
from .spherical_source_chart import SphericalSourceChart,DirectionObservation
def refuse(fn):
    try:fn()
    except ValueError:return 1
    raise AssertionError('unsafe acceptance')
def chart_from(row,pin):
    results=row['results'];bs=(SphericalBand(0,7,tuple(results[0]['weights'])),SphericalBand(8,15,tuple(results[1]['weights'])),SphericalBand(16,21,tuple(results[2]['weights']),28))
    # Exact published calibration artifact + panel identity; source split
    # recipe is in A93. This is a result binding, not independent review.
    cp=sha256(json.dumps(dict(artifact=pin,seed=row['seed'],device=row['fit_device'],source=PIN),sort_keys=True).encode()).hexdigest()
    return SphericalSourceChart(PIN,cp,bs,((1.,),tuple(results[1]['mix']),tuple(results[2]['mix'])))
def cold(bundle):
    chart=SphericalSourceChart.parse(bytes.fromhex(bundle['chart']))
    out=[]
    for row in bundle['observations']:
        atoms=tuple((a,tuple(x),w)for a,x,w in row['atoms']);o=DirectionObservation(row['identity'],row['epoch'],PIN,atoms)
        out.append(chart.encode(o,512).payload.hex())
    return out
def run(row,pin,rec):
    chart=chart_from(row,pin);assert SphericalSourceChart.parse(chart.wire())==chart
    seed=row['seed']+15001;rng=np.random.default_rng(seed);by={}
    for i,r in enumerate(rec):
        if r[1]==row['fit_device']:by.setdefault(r[0],[]).append(i)
    users=sorted(by);count=dict(mixtures=0,exact_prefix=0,exact_cold=0,restores=0,stale_refused=0,rotated_refused=0);err=[];kernel_err=[];coldrows=[];expected=[]
    for j in range(24):
        u=rng.choice(users,(2,4,8)[j%3],replace=False);ix=[int(rng.choice(by[a]))for a in u]
        atoms=[]
        for i in ix:
            r=rec[i];atoms.append((f'{r[0]}/{r[1]}/{r[2]}',tuple(map(float,r[4][0])),float(r[4][2]/9.81)))
        atoms=tuple(sorted(atoms));o=DirectionObservation(f'numerical-mixture-{seed}-{j}',0,PIN,atoms)
        a,b,v=[chart.encode(o,w)for w in (64,256,512)]
        assert a.payload==b.payload[:256]and b.payload==v.payload[:1024];count['exact_prefix']+=2
        # Compare mixed weighted dot against independently computed
        # normalized Legendre kernel sum on actual observed point pairs.
        independent=sum(w*sum(xa*xb*chart.bands[k].kernel(o.points[i:i+1],o.points[t:t+1])[0]for i,xa in enumerate(o.amplitudes)for t,xb in enumerate(o.amplitudes))for k,w in enumerate(chart.mixes[2]))
        kernel_err.append(abs(chart.similarity(v,v)-independent))
        R=Rotation.identity()
        for d in Rotation.from_rotvec(-rec[ix[0]][5]):R=d*R
        q=chart.rotate(v,o,R)
        rotated=DirectionObservation(o.identity+'-numeric-only',0,PIN,tuple((a,tuple(map(float,R.apply(x))),w)for a,x,w in atoms))
        err.append(float(np.max(abs(q.values-chart.encode(rotated,512).values))))
        count['rotated_refused']+=refuse(lambda:chart.verify(q,o))
        n=DirectionObservation(o.identity,1,PIN,atoms[1:]);z=chart.revise(v,o,n,atoms[0][0])
        count['stale_refused']+=refuse(lambda:chart.verify(v,n))
        restore=DirectionObservation(o.identity,2,PIN,atoms);rr=chart.revise(z,n,restore,atoms[0][0]);assert rr.payload==v.payload;count['restores']+=1
        coldrows.append(dict(identity=o.identity,epoch=o.epoch,atoms=o.atoms));expected.append(v.payload.hex());count['mixtures']+=1
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'cold.json';path.write_text(json.dumps(dict(chart=chart.wire().hex(),observations=coldrows)))
        out=json.loads(subprocess.check_output([sys.executable,'-m',__package__+'.benchmark_spherical_source_chart','--cold',str(path)],text=True));assert out==expected;count['exact_cold']=len(out)
    return dict(seed=row['seed'],device=row['fit_device'],chart_pin=chart.pin,chart_bytes=len(chart.wire()),count=count,max_rotation_error=max(err),max_kernel_error=max(kernel_err))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--cold',type=Path);a=p.parse_args()
    if a.cold:print(json.dumps(cold(json.loads(a.cold.read_text()))));sys.exit(0)
    rec,miss=load(a.root);data=Path(__file__).with_name('A93_RESULTS.json').read_bytes();pin=sha256(data).hexdigest();out=[]
    for row in json.loads(data)['rows']:
        out.append(run(row,pin,rec));print(out[-1],flush=True)
        Path(__file__).with_name('A98_RESULTS.json').write_text(json.dumps(dict(scope='Actual A93 learned spherical chart wire and WISDM observed component mixtures (numerical grouping), explicit rotated candidate separate from source, exact prefix/revision/cold source bytes, not source authentication',archive=PIN,source='https://doi.org/10.24432/C5HK59',calibration_result_pin=pin,rows=out,complete=len(out)==6),indent=2,sort_keys=True)+'\n')
