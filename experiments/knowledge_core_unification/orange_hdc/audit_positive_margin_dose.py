import json,sys,hashlib
from pathlib import Path
import numpy as np
from audit_feature_blocks import raw_feature
THRESHOLDS=(0.,.01,.03,.05,.10)
def run(path):
    raw=path.read_bytes();doc=json.loads(raw);assert doc['status']=='complete'and doc['root_restored'];out={}
    for mode,a in doc['B_arms'].items():
        rows=[];missing=[];last={};changes=[]
        for l in a['lessons']:
            for c in l['credit']:
                z=c.get('local');phase='STOP'if c['target']==50256 else'ONSET'
                if z is None or not c.get('native_updated'):
                    missing.append(dict(wave=l['wave'],sid=l['sid'],phase=phase,loss_status=c.get('loss_status')));continue
                x=raw_feature(z);target=int(c['target']);key=(l['sid'],phase,target)
                rec=dict(wave=l['wave'],sid=l['sid'],phase=phase,target=target,pre=float(z['pre_margin']),post=float(z['post_margin']),
                         applied=float(z['applied_norm']),requested=float(z['requested_norm']),feature_sha=z['feature_sha'],ticks=c['ticks'])
                if key in last:
                    prior,p=last[key];changes.append(dict(sid=l['sid'],phase=phase,from_wave=p['wave'],to_wave=l['wave'],
                        before_margin=p['pre'],after_margin=rec['pre'],cosine=float(x@prior/(np.linalg.norm(x)*np.linalg.norm(prior)))))
                last[key]=(x,rec);rows.append(rec)
        stats=[]
        for phase in('ONSET','STOP','all'):
            for wave in ('B1','B2_B3','all'):
                r=[v for v in rows if (phase=='all'or v['phase']==phase)and(wave=='all'or(v['wave']==1 if wave=='B1' else v['wave']>=2))]
                if not r:continue
                d=sum(v['applied']for v in r)
                stats.append(dict(phase=phase,wave=wave,n=len(r),actual_total_dose=d,thresholds=[dict(threshold=t,
                  winning_count=sum(v['pre']>t for v in r),winning_dose=sum(v['applied']for v in r if v['pre']>t),
                  fraction=sum(v['applied']for v in r if v['pre']>t)/max(d,1e-30))for t in THRESHOLDS]))
        out[mode]=dict(rows=rows,missing=missing,changes=changes,stats=stats)
    return dict(seed=doc['seed'],sha=hashlib.sha256(raw).hexdigest(),arms=out)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(dict(status='complete',rows=[run(Path(p))for p in sys.argv[2:]]),indent=2)+'\n')
