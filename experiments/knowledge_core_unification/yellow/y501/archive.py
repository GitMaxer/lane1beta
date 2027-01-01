"""Conditional detached math on previously observed local comparator arrays.
No actual current chemistry or native intervention claimed."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y501.tonic import plan,Limits,unpack,verify

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.archive.read_bytes();x=json.loads(raw);rows=[]
 for phase,panel in x['anchors'].items():
  for r in panel['rows']:
   for z,l in r['local'].items():
    if 'gap' not in l:continue
    g=np.array(l['gap']);k=np.array(l['slope']);e=np.array(l['eligible_mask'],bool);s=e&(g>0);assert int(s.sum())==l['base_spikes']==l['actual_spikes'];tick=r['tick'];zone=int(z)
    # Synthetic safe gate for CONDITIONAL mathematical reachability only.
    chem=dict(tick=tick,phase='awake',atp=[1.,1.],ado=[0.,0.],global_ado=0.)
    q=plan(g,k,e,s,chem=chem,tick=tick,zone=zone,mode='active');sh=plan(g,k,e,s,chem=chem,tick=tick,zone=zone,mode='sham');assert verify(q) and verify(sh)
    rows.append(dict(phase=phase,tick=tick,zone=zone,stock=int(s.sum()),eligible=int(e.sum()),Y434_target=l['target'],Y434_reallocation_l1=l['anchor_tonic_l1'],active_status=q['status'],active_reason=q['reason'],active_count=int(unpack(q['predicted_mask']).sum()),active_extra=q['extra_units']/256,mandatory=q['mandatory'],reachable=len(q['reachable_costs']),sham_status=sh['status'],sham_count=int(unpack(sh['predicted_mask']).sum()),sham_extra=sh['extra_units']/256))
 a.out.write_text(json.dumps(dict(scope='conditional detached feasibility on archived actual comparator arrays; synthetic safety gate, no actual chemistry or native efficacy',archive_sha=sha256(raw).hexdigest(),rows=rows),indent=2));print(rows)
if __name__=='__main__':main()
