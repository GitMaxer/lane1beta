"""Locked complete detached composition lifecycle, no native physical ticks."""
import argparse,json,hashlib
from pathlib import Path
from .composed_palette import *
from .source_calibration import fit
V={'quartz lamp':(1.,)+(0.,)*63,'obsidian lamp':(0.,1.)+(0.,)*62}
QUERIES=(('cobalt','visible',1,False),('cobalt','infrared',1,False),('indigo','visible',1,False),('silver','visible',2,False),('violet','visible',1,False),('teal','visible',1,False),('cobalt','uv',1,False),('silver','visible',1,False),('cobalt','visible',1,True))
EXPECTED={'initial':(None,)*9,'acquire':('high','low','low','high','high',None,None,None,None),'revise':('low','low','low','low','high',None,None,None,None),'revoke':('low','low','low','low',None,None,None,None,None),'conflict':(None,'low','low',None,None,None,None,None,None)}
def run():
 rows=[];states=[];changes=[]
 for width in (256,512):
  m=ComposedMemory.initial(width);frozen=ComposedMemory.initial(width)
  theta=fit(m,FIXTURES,V.__getitem__);frozen_theta=fit(frozen,FIXTURES,V.__getitem__);h=theta.fingerprint
  for phase in EXPECTED:
   if phase=='acquire':change=m.aliases(ALIAS_ACQUIRE)
   elif phase=='revise':change=m.aliases(ALIAS_REVISE)
   elif phase=='revoke':change=m.revoke_alias('violet','visible')
   elif phase=='conflict':change=m.conflict_alias('cobalt','visible','amber')
   else:change=None
   if change is not None:
    assert change.status=='source_and_memory_current' and not change.execution_permitted
    changes.append(dict(width=width,phase=phase,receipt=asdict(change)))
   epoch,generation=m.pin();mem=m.interface.gate.issued.memory
   states.append(dict(width=width,phase=phase,epoch=epoch,generation=generation,theta_sha=h,signal_bytes=sum(len(p.signal)for p in mem.blocks),page_signal_sha=[hashlib.sha256(p.signal).hexdigest()for p in mem.blocks]))
   for i,(s,c,k,u) in enumerate(QUERIES):
    for arm in ('hybrid','flat','frozen'):
     mm=frozen if arm=='frozen' else m;tt=frozen_theta if arm=='frozen' else theta;before=mm.pin()
     r=compose(mm,tt,tt.fingerprint,s,c,k,flat=arm=='flat',uncertain=u)
     assert mm.pin()==before and theta.fingerprint==h and not r['source_authority'] and not r['execution_permitted']
     expected=None if arm=='frozen' else EXPECTED[phase][i];assert r['value']==expected and (r['vector'] is None)==(expected is None)
     rows.append(dict(width=width,phase=phase,query=i,subject=s,context=c,alias_hops=k,uncertain=u,arm=arm,expected=expected,receipt=r))
 return dict(scope='actual detached HKB source journal, proof DAG and source geometry; synthetic authored relation facts; no native physical ticks',physical_ticks=0,rows=rows,memory_states=states,changes=changes)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();d=run();a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n')
 print('rows',len(d['rows']),'positive',sum(r['expected'] is not None for r in d['rows']),'physical_ticks',d['physical_ticks'])
if __name__=='__main__':main()
