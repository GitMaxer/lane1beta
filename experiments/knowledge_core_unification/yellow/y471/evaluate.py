"""Audit actual event receipts, fit independent owner-disjoint policy, freeze held.
Counterfactual prefix costs concern source-free windows only, not delivered
knowledge. No future event mask enters policy decision.
"""
import argparse,json,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .capture import FIT,CAL,HELD,WINDOWS,TARGET,N
from .policy import fit,fixed,persistence
from ..y451.event import opportunities
from ..y431.branch_codec import BranchCodec
from ..y436.minimax_schedule import plan
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket

def load(p):
 raw=p.read_bytes();d=json.loads(raw);seed=d['seed'];assert d['status']=='complete' and len(d['rows'])==N and d['physical_ticks']==8+24*N+20*int(d['trained'])
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);prior=opportunities(d['warmup']['frames'])[:,:,0];last=d['warmup']['after'];lasttick=d['warmup']['frames'][-1]['tick']
 for i,r in enumerate(d['rows']):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));packet=q.validate(m);assert r['index']==i and r['h_bitwise'] and r['source']==packet.source_pin and r['field_sha']==packet.h_sha and r['h_bytes_sha']==hashlib.sha256(packet.h().tobytes()).hexdigest()
  f=r['frames'];assert len(f)==24 and [x['tick'] for x in f]==list(range(lasttick+1,lasttick+25)) and r['before']==last and r['pre']['clock']==[lasttick,lasttick] and r['history']==prior.tolist()
  op=opportunities(f);counts=[op[:h,:,0].sum(0).tolist() for h in WINDOWS];assert counts==r['counts'];assert r['zone_horizon']==[next((h for h,c in zip(WINDOWS,counts) if c[z]>=TARGET),None) for z in range(2)]
  assert all(b[1]==a[0] for b,a in zip(r['bounds'],r['bounds'][1:])) and r['bounds'][0][0]==r['before'] and r['bounds'][-1][1]==r['after'];lasttick=f[-1]['tick'];prior=op[-8:,:,0];last=r['after']
 return d,hashlib.sha256(raw).hexdigest()

def grade(panel,row,pred):
 h=pred['horizon'];result=dict(horizon=h,zones=pred['zones'],status=pred['status'],available=False,structural=False,map_receipt=None,ticks=h or 0)
 if h is None:return result
 cnt=np.asarray(row['counts'])[WINDOWS.index(h)];result['available']=bool(np.all(cnt>=TARGET))
 if not panel['codecs'] or not result['available']:return result
 cs=tuple(BranchCodec(tuple(c['positions']),tuple(c['electrodes']),tuple(c['gains']),c['width'],c['k'],c['map_sha']) for c in panel['codecs']);op=opportunities(row['frames'][:h]);selected=np.zeros_like(op)
 for z in range(2):
  horizon=pred['zones'][z];slots=np.flatnonzero(op[:horizon,z].any(1))[:TARGET];selected[slots,z]=op[slots,z]
 try:mp=plan(cs,selected,support_version='Y471-observed-selected-prefix',method='facet',min_active_facets=4);result['structural']=True;result['map_receipt']=mp.map_sha
 except ValueError as ex:result['map_refusal']=str(ex)
 return result

def summarize(rows):
 return dict(attempts=len(rows),forecast=sum(r['horizon'] is not None for r in rows),available=sum(r['available'] for r in rows),false_forecast=sum(r['horizon'] is not None and not r['available'] for r in rows),actual_structural_map=sum(r['structural'] for r in rows),forecast_cost=sum(r['ticks'] for r in rows),cost_per_available=None if not any(r['available'] for r in rows) else sum(r['ticks'] for r in rows)/sum(r['available'] for r in rows))

def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('out',type=Path);a=p.parse_args();panels={};raw={}
 for s in FIT+CAL+HELD:panels[s],raw[str(s)]=load(a.directory/f'{s}.json')
 policies={mode:fit([panels[s] for s in FIT],[panels[s] for s in CAL],mode) for mode in ('full','chem')};rows=[]
 for s in HELD:
  d=panels[s]
  for r in d['rows']:
   decisions={mode:v.predict(r) for mode,v in policies.items()};decisions.update({f'fixed{h}':fixed(r,h) for h in WINDOWS});decisions['persistence']=persistence(r);rr=dict(seed=s,index=r['index'],source=r['source'],field_sha=r['field_sha'],actual_counts=r['counts'],decisions={k:grade(d,r,v) for k,v in decisions.items()});rows.append(rr)
 names=tuple(rows[0]['decisions']);result=dict(physical_ticks=sum(d['physical_ticks'] for d in panels.values()),raw_manifest=raw,fit_owners=FIT,cal_owners=CAL,held_owners=HELD,policy={k:asdict(v) for k,v in policies.items()},held=rows,summary={k:summarize([r['decisions'][k] for r in rows]) for k in names},structural_refusals=[s for s,d in panels.items() if not d['codecs']],scope='physical neutral forecast; selected prefix costs counterfactual zero-drive only; no physical field delivery or native answer claim')
 a.out.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n');print(result['summary'])
if __name__=='__main__':main()
