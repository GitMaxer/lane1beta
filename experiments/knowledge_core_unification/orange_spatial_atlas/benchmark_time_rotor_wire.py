"""A63 WISDM actual measured time parameter and standalone normalized-time wire.
Compare A56 sample-index reference, exact time-aware DP and quantized
wire; evaluated measured path, no prediction of between-sample truth.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_wisdm_rotor_segments import load,PIN
from .adaptive_rotor_segments import prefix
from .optimal_rotor_segments import costs,solve,encode_plan
from .continuous_rotor_wire import ContinuousRotorWire

def run(root,prior):
    data,_=load(root,with_times=True);before=json.loads(prior.read_text())
    old={(r['group'],r['device'],r['activity']):r['optimal']for r in before['rows']};out=[]
    for i,(u,device,act,steps,t) in enumerate(data):
        p=prefix(steps);s,m=costs(p,t);plan=solve(s,m,32);con=solve(s,m,32,max_error=.35);dt=np.diff(t);tt=(t-t[0])/(t[-1]-t[0])
        def measure(pl,k):
            c=encode_plan(p,pl,k);wire=ContinuousRotorWire.encode(c,t);wire=ContinuousRotorWire.parse(wire.wire());q=wire.evaluate(tt)
            e=(q*p.inv()).magnitude();return dict(rmse=float(np.sqrt(np.mean(e*e))),max=float(e.max()),endpoint=float(e[-1]),bytes=len(wire.wire()))
        d={str(k):measure(plan,k)for k in (8,16,32)}
        qualified=None
        for k,r in enumerate(con.scores[1:],1):
            if not np.isfinite(r)or r>len(p)*.15**2:continue
            v=measure(con,k)
            if v['rmse']<=.15 and v['max']<=.35 and v['endpoint']<=1e-5:qualified=dict(k=k,**v);break
        ref=old[u-1600,device,act];out.append(dict(group=u-1600,device=device,activity=act,time_cv=float(np.std(dt)/np.mean(dt)),timed=d,prior={k:ref[k]for k in d},qualified=qualified))
        if (i+1)%200==0:print('paths',i+1,flush=True)
    summ={}
    for k in ('8','16','32'):
        z=[r['timed'][k]for r in out];base=[r['prior'][k]for r in out]
        summ[k]=dict(timed_rmse=float(np.mean([x['rmse']for x in z])),sample_rmse=float(np.mean([x['rmse']for x in base])),better=sum(a['rmse']<b['rmse']for a,b in zip(z,base)),bytes=z[0]['bytes'])
    q=[r['qualified']for r in out if r['qualified']is not None]
    return dict(scope='actual measured timestamps, continuous normalized-time quaternion wire, discrete observed reconstruction only',archive=PIN,records=len(out),summary=summ,qualification=dict(qualified=len(q),refused=len(out)-len(q),mean_bytes=float(np.mean([x['bytes']for x in q])),median_bytes=float(np.median([x['bytes']for x in q]))),rows=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    j=run(a.root,Path(__file__).with_name('A56_RESULTS.json'));Path(__file__).with_name('A63_RESULTS.json').write_text(json.dumps(j,indent=2,sort_keys=True)+'\n');print(j['summary'],j['qualification'],flush=True)
