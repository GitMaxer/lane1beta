"""Seal only independently audited predeclared FIT/CAL panels; no HELD read."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from experiments.knowledge_core_unification.yellow.y537.compute_prior import FIT,CAL,HELD,fit_models,select,replay
from experiments.knowledge_core_unification.yellow.y485.online import digest
def run(directory):
 result=dict(status='training_refused',fit_all=[],cal_all=[],held_ids=HELD,models={},scope='compute-g prior only; exact current action-conditioned preview labels; no physical authority',feature_sha=sha256(Path(__file__).with_name('compute_prior.py').read_bytes()).hexdigest(),protocol_sha=sha256(Path(__file__).with_name('PROTOCOL.md').read_bytes()).hexdigest())
 pp=[]
 for cohort,ids in [('fit',FIT),('cal',CAL)]:
  panels=[]
  for s in ids:
   raw=(directory/f'panel_{s}.json').read_bytes();p=json.loads(raw);assert p['owner']==s and p['cohort']==cohort
   result[cohort+'_all'].append(dict(owner=s,status=p['status'],archive_sha=p['archive_sha'],panel_sha=sha256(raw).hexdigest(),physical_ticks=p['physical_ticks'],preview_ticks=p['preview_ticks'],labels=sum(type(r['label']) is bool for r in p.get('rows',[])),positive=sum(r['label'] is True for r in p.get('rows',[]))))
   if p['admitted']:panels.append(p)
  pp.append(panels)
 f,c=pp
 if len(f)!=2 or not c or len({r['label'] for q in c for r in q['rows'] if type(r['label']) is bool})<2:
  result['reason']='insufficient admitted FIT/CAL owners or actual CAL classes';return result
 try:m=fit_models(f)
 except ValueError as ex:result['reason']=str(ex);return result
 precal=Path(__file__).with_name('fit_precal.json');raw=precal.read_bytes();p=json.loads(raw);assert tuple(p['fit_ids'])==FIT and p['feature_sha']==result['feature_sha'] and p['panel_sha']==[v['panel_sha'] for v in result['fit_all']] and digest(p['models'])==digest({k:asdict(v) for k,v in m.items()}),'exact FIT-only coefficient seal before CAL access';result['fit_precal_sha']=sha256(raw).hexdigest()
 result['models']=select(m,c);result['fit_models']={k:asdict(v) for k,v in m.items()};result['controls']={k:[dict(owner=p['owner'],**replay(None,p['episodes'],k)) for p in c] for k in ('always','periodic')};result['status']='sealed'
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.directory);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print(d['status'],sha256(a.out.read_bytes()).hexdigest(),[(k,v['selected']['model'] if v['selected'] is not None else None) for k,v in d['models'].items()])
