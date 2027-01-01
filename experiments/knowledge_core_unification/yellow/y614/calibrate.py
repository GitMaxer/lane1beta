"""Join independent actual Y609 receipts to exact past-only event/routing forecast."""
import hashlib,json,argparse
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y604.archive import calibrate as event_calibrate
from experiments.knowledge_core_unification.yellow.y606.event_rank import Predictor,prediction_material
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y614.model import row_features,fit,scores,metric
SEEDS=(28641,28643,28647);EVENT_LOCK='b4c22108af880d4995cb1b01bb5960733dc1b26eee4a9fdb8e6e277749321f16'
POLICIES=('event','route','markov','beta','conditional')
def load(root,caldir,route_lock,event_lock):
 seal,rw,rb,ew,eb=event_calibrate(caldir,json.loads(route_lock.read_text()));assert digest(seal)==digest(json.loads(event_lock.read_text())) and seal['seal']==EVENT_LOCK
 all_rows={};pins=[]
 for s in SEEDS:
    au=json.loads((root/f'{s}.audit.json').read_text());d=json.loads((root/f'{s}.json').read_text())
    assert au['seed']==s and hashlib.sha256((root/f'{s}.json').read_bytes()).hexdigest()==au['raw_sha']
    raw=(root/f'{s}.history.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==d['history_sha'];history=[json.loads(i) for i in raw.splitlines()];assert len(history)==au['history_ticks']
    pr=Predictor(rw,rb,ew);last=0;panels=[]
    for p,item in zip(au['panels'],d['panels'],strict=True):
        t=item['slot'];rpath=root/f'{s}_t{t}'/f'{s}.json';b=rpath.read_bytes();assert hashlib.sha256(b).hexdigest()==item['raw_sha']==p['raw_sha'];r=json.loads(b)
        for h in history[last:t]:
            z=pr.predict(h['pre']);assert digest(prediction_material(z))==h['prediction_sha'];f=h['frame'];pr.advance(z,f['active'],events(f,f['tick'],4,2))
        last=t
        if p['admission']!='current_panel':panels.append(dict(slot=t,rows=[],admission=p['admission']));continue
        pre=r['current_scope']['resource'];assert digest(pre)==digest(history[t-1]['post'])
        pred=pr.predict(pre);assert digest(prediction_material(pred))==r['prediction_sha']
        cand=r['nominal_proposals'];rows=row_features(cand,pre,pred);assert len(rows)==len(p['arms'])
        active=set(p['actual_route'])
        for q in rows:
            a=p['arms'][str(q['zone'])];q['active']=q['zone'] in active;q['qualified']=a['status']=='qualified_actual';assert not q['qualified'] or q['active']
            assert q['mass']==a['nominal_mass_units']
        panels.append(dict(slot=t,rows=rows,admission='current_panel'))
    all_rows[s]=panels;pins.append(dict(seed=s,owner_audit_sha=hashlib.sha256((root/f'{s}.audit.json').read_bytes()).hexdigest(),raw_sha=au['raw_sha'],history_sha=d['history_sha']))
 return all_rows,pins
def evaluate(panels,w,beta):
    out={k:dict(nll=0.,brier=0.,candidate_rows=0,top_qualified=0,panels=0) for k in POLICIES}
    for panel in panels:
        rows=panel['rows']
        if not rows:
            for v in out.values():v['panels']+=1
            continue
        p=scores(rows,w,beta)
        for k in POLICIES:
            v=out[k];v['panels']+=1
            for r in rows:
                a,b=metric(p[r['zone']][k],r['qualified']);v['nll']+=a;v['brier']+=b;v['candidate_rows']+=1
            rank=min(rows,key=lambda r:(-p[r['zone']][k],r['mass'],r['zone']));v['top_qualified']+=int(rank['qualified'])
    for v in out.values():
        n=v['candidate_rows'];assert n>0;v['nll']/=n;v['brier']/=n
    return out
def main(root,caldir,route_lock,event_lock):
    owners,pins=load(root,caldir,route_lock,event_lock);o=[]
    for s in SEEDS:
        fit_rows=[r for t in SEEDS if t!=s for panel in owners[t] for r in panel['rows']];w,beta=fit(fit_rows);m=evaluate(owners[s],w,beta)
        base=min((k for k in POLICIES if k!='conditional'),key=lambda k:(m[k]['nll'],k))
        o.append(dict(seed=s,metrics=m,best_control=base,gain=1-m['conditional']['nll']/m[base]['nll'],cal_active=sum(r['active'] for r in fit_rows),cal_qualified=sum(r['qualified'] for r in fit_rows),coeff_sha=digest(w.tolist())))
    pooled={}
    for k in POLICIES:
        a=[q['metrics'][k] for q in o];n=sum(v['candidate_rows'] for v in a)
        pooled[k]=dict(candidate_rows=n,nll=sum(v['candidate_rows']*v['nll'] for v in a)/n,brier=sum(v['candidate_rows']*v['brier'] for v in a)/n,top_qualified=sum(v['top_qualified'] for v in a),panels=sum(v['panels'] for v in a))
    ctrl=min((k for k in POLICIES if k!='conditional'),key=lambda k:(pooled[k]['nll'],k));g=1-pooled['conditional']['nll']/pooled[ctrl]['nll']
    ok=g>=.05 and pooled['conditional']['brier']<=pooled[ctrl]['brier'] and all(q['gain']>=0 for q in o) and sum(q['gain']>0 for q in o)>=2 and pooled['conditional']['top_qualified']>=max(pooled[k]['top_qualified'] for k in POLICIES if k!='conditional') and all(q['metrics']['conditional']['top_qualified']>=q['metrics']['event']['top_qualified'] for q in o)
    all_fit=[r for panels in owners.values() for p in panels for r in p['rows']];w,b=fit(all_fit)
    return dict(status='calibration_leave_one_owner_out_only',owners=o,pooled=pooled,pins=pins,strict_cal_gate=bool(ok),best_control=ctrl,pooled_gain=g,all_cal_coeff_sha=digest(w.tolist()),cal_candidate_rows=len(all_fit),cal_active_rows=sum(r['active'] for r in all_fit),cal_success_rows=sum(r['qualified'] for r in all_fit),committed=0,speculative=0,physical_authority=False,production_activation=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('cal',type=Path);p.add_argument('route_lock',type=Path);p.add_argument('event_lock',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=main(a.raw,a.cal,a.route_lock,a.event_lock);a.out.write_text(json.dumps(d,indent=2));print({k:v for k,v in d.items() if k not in ('owners','pins')})
