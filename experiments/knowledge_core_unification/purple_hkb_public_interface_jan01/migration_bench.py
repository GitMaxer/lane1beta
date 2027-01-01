import json,time,statistics,numpy as np
from .migration import Migrator
from .test_interface import boot,key,add
from ..hkb.superposition import _probe


def run():
 results=[]
 for seed in (18751,18757,18761):
  for codec,opts in (('stock',dict(width=256)),('hybrid',dict(width=512)),('budget',dict(budget=20000))):
   w,b=boot('budget',seed,'tight');g=b.gate;initial={who:b.read(_probe(key(who)).wire()) for who in w.states}
   pending=b.write(add(w));assert pending.status=='source_committed_memory_pending'
   epoch=w.body._atlas.epoch;journal=tuple(w.body._journal);migration=Migrator(b)
   start=time.perf_counter();receipt=migration.commit(migration.prepare(codec,**opts));cost=(time.perf_counter()-start)*1e3
   assert receipt.source_directory==pending.source_directory and receipt.source_epoch==epoch==w.body._atlas.epoch and tuple(w.body._journal)==journal and not g.guard.current()
   old=0;worst=0.
   for who,prior in initial.items():
    now=b.read(_probe(key(who)).wire());assert now.factual==prior.factual and now.geometry['levels']==prior.geometry['levels'] and now.geometry['proof']==prior.geometry['proof']
    a,q=prior.geometry['relations'],now.geometry['relations'];assert [i for i,_ in a]==[i for i,_ in q]
    diff=float(np.max(np.abs(np.asarray([x for _,x in a])-np.asarray([x for _,x in q])),initial=0));assert diff<=1e-8;worst=max(worst,diff);old+=1
   new=b.read(_probe(key('duplicate')).wire());assert new.factual['status']=='observed' and new.geometry['status']=='recovered'
   results.append(dict(seed=seed,codec=codec,old=old,new=1,exact_source_directory=True,source_epoch_unchanged=True,source_journal_unchanged=True,old_gate_retired=True,migration_ms=cost,old_error_max=worst))
 return results
if __name__=='__main__':print(json.dumps(run(),indent=2))
