"""Read-only actual Y470 stock-anchor bases and configured pair audit.
No answer or held outcome is read for selection. This is planning feasibility,
not executed sidecar or native speech; actual base must be reverified later.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from .joint_dose import joint_slot,verify_base,digest,mass,rational
from ..y459.capture import fixture
from ..y427.authority import QualifiedPacket
from ..y431.branch_codec import BranchCodec
from ..y436.minimax_schedule import plan
from ..y440.exact import allocate
from ..y442.physio_cover import unpack
from ..y467.adapter import plans
from experiments.knowledge_core_unification.hkb.bound_world import HOME

def audit(p):
 raw=p.read_bytes();x=json.loads(raw);seed=x['seed'];w,m,sources,fits,held=fixture(seed);cs=tuple(BranchCodec(tuple(c['positions']),tuple(c['electrodes']),tuple(c['gains']),c['width'],c['k'],c['map_sha']) for c in x['codecs']);mp=plan(cs,np.asarray(x['map']['opportunities']),support_version='Y470-first3-own-zone-fixed24',method='facet',min_active_facets=4);assert mp.map_sha==x['map']['map_sha'];base=x['anchor']['run']['rows'];assert all(len(z)==24 for z in base);out=[]
 for pp in x['cases']:
  # Only source/typed packet and anchor physical base are read; no held speech.
  case=pp['case'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',case['source'],'patient'));packet=q.validate(m);assert packet.source_pin==pp['source_pin'] and packet.h_sha==pp['field_sha'];trials=plans(mp,q,m);c=trials['event'][0];s=trials['sham'][0];records=[]
  for z in range(2):
   for t in range(24):
    a=unpack(base[z][t]['raw_input']);v=c[z][t];u=s[z][t]
    if not np.any(v) and not np.any(u):continue
    old=[allocate(a,r)[1]['status'] for r in (v,u)];o,meta=joint_slot((a,a),(v,u));ok=bool(o is not None)
    if ok:assert all(verify_base(a,r,meta,i) for i,r in enumerate(o)) and mass(o[0])==mass(o[1]);
    records.append(dict(zone=z,tick=t,old=old,new=meta['status'],reason=meta['reason'],planned_mass=meta['planned_mass'],common_mass=meta['common_mass'],common_offset=meta['common_offset'],max_coordinate_error=meta.get('max_coordinate_error'),base_sha=digest(a)))
  out.append(dict(case_id=case['id'],source=case['source'],old_all=all(r['old']==['exact','exact'] for r in records),joint_all=all(r['new']=='exact' for r in records),slots=records))
 return dict(seed=seed,raw_sha=hashlib.sha256(raw).hexdigest(),cases=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('out',type=Path);a=p.parse_args();rows=[audit(a.directory/f'{s}.json') for s in (27561,27563,27567)];slots=[v for r in rows for c in r['cases'] for v in c['slots']];cases=[c for r in rows for c in r['cases']];result=dict(panels=rows,summary=dict(cases=len(cases),old_all=sum(c['old_all'] for c in cases),joint_all=sum(c['joint_all'] for c in cases),slots=len(slots),old_slots=sum(v['old']==['exact','exact'] for v in slots),joint_slots=sum(v['new']=='exact' for v in slots),shifted=sum(v['reason']=='nearest_common_mass' for v in slots),newly_supported_slots=sum(v['new']=='exact' and v['old']!=['exact','exact'] for v in slots)),scope='actual archived stock base planning only, 0 current native ticks; no held output tuning, fail closed when actual base changes');a.out.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n');print(result['summary'])
if __name__=='__main__':main()
