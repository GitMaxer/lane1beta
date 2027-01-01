"""Separate fresh evaluator-only full wall timing; primary held code unchanged."""
import time,json
from pathlib import Path
import bench38 as m
from controller38 import ExternalController
class Timed(ExternalController):
 def apply(self,*args,**kwargs):
  start=time.perf_counter_ns();r=super().apply(*args,**kwargs);r['total_apply_ns']=time.perf_counter_ns()-start;return r
if __name__=='__main__':
 m.ExternalController=Timed;m.WORLDS[81106]=(256,4,'persistent',0,'all');cap,_=m.fresh_fit();cal,_=m.fresh_pair_cal(cap);out=[]
 for batch in (False,True):
  start=time.perf_counter_ns();w=m.run38(81106,batch,cap,cal);wall=time.perf_counter_ns()-start;steps=[s for r in w['rows'] for s in r['steps']];out.append(dict(strategy=w['strategy'],wall_ns=wall,measured=sum(len(r['measured_set']) for r in w['rows']),commits=w['commits'],total_apply_ns=sum(s['commit']['total_apply_ns'] for s in steps if s['commit'] is not None),issue_ns=sum(s['resource']['issue_ns'] for s in steps),verify_ns=sum(s['resource']['verify_ns'] for s in steps),preference=tuple(r['result']['preferred'] for r in w['rows']),field_sha=tuple(__import__('hashlib').sha256(json.dumps(r['final_fields'],sort_keys=True).encode()).hexdigest() for r in w['rows'])))
 Path('timing-diagnostic.json').write_text(json.dumps(out,indent=1,sort_keys=True));print(json.dumps(out,indent=1))
