"""Actual HKB alternative resonance lifecycle, exact-flat and narrow single controls."""
import argparse,json
from pathlib import Path
from .hkb_palette import PaletteMemory,ACQUIRE,REVISE
from .resonance_alternatives import fit,read
from .source_calibration import fit as single_fit,read as single_read
FIX=(('quartz','visible','quartz lamp'),('onyx','visible','onyx lamp'),('obsidian','visible','obsidian lamp'))
V={'quartz lamp':(1.,)+(0.,)*63,'onyx lamp':(0.,1.)+(0.,)*62,'obsidian lamp':(0.,0.,1.)+(0.,)*61}
def run():
 rows=[];controls=[]
 for w in (256,512):
  m=PaletteMemory.initial(w);m.writes(ACQUIRE);t=fit(m,FIX,V.__getitem__)
  def panel(phase,theta,queries):
   for s,c,u in queries:
    a=read(m,theta,s,c,expected_theta_sha=theta.fingerprint,uncertain=u);b=read(m,theta,s,c,expected_theta_sha=theta.fingerprint,uncertain=u,flat=True)
    def sig(r):return(r['status'],r['value'],tuple((x['id'],x['vector'],x['current_stable'])for x in r['alternatives']),r['current_competitors'],r['unresolved_roster'],r['selected'],r['selected_vector'])
    assert sig(a)==sig(b)
    for arm,r in [('hybrid',a),('flat',b)]:rows.append(dict(width=w,phase=phase,source=s,context=c,uncertain=u,arm=arm,receipt=r))
  standard=(('quartz','visible',False),('amber','infrared',False))
  panel('initial',t,(('amber','visible',False),('amber','infrared',False),('amber','uv',False),('amber','visible',True)))
  single=single_fit(m,(FIX[0],FIX[2]),V.__getitem__);r=single_read(m,single,'amber','visible',expected_theta_sha=single.fingerprint)
  assert r.vector==V['quartz lamp'];controls.append(dict(width=w,scope='explicitly narrower single-source roster, not equal roster',status=r.status,selected_vector=r.vector))
  m.writes(REVISE);panel('target_revise',t,(('amber','visible',False),))
  m.writes((('onyx','visible',56,1),));panel('same_class_revise',t,standard)
  m.writes((('onyx','visible',8,2),));panel('class_move',t,standard)
  t2=fit(m,FIX,V.__getitem__);assert t2.fingerprint!=t.fingerprint;panel('explicit_refit',t2,standard)
  m.revoke_one('onyx','visible');panel('weak_roster',t2,standard)
 return dict(scope='actual detached HKB, synthetic source vector alternatives/no native physics',physical_ticks=0,rows=rows,narrow_single_controls=controls)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();d=run();a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print(len(d['rows']),'exact alternative-envelope rows')
if __name__=='__main__':main()
