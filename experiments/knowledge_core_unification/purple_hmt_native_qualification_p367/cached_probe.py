"""P375: optional owner-scoped backup reuse for strict HMT3 probes.
Uses native ExternalEvaluationBackupCache with verify_content=True via
strict_content. Physical rollouts, target separation, and source guards remain
unchanged. No default activation. Exclusive disposable owner only.
"""
import functools,threading
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.organism import harmonic_native_probe as native
_LOCK=threading.RLock()

def run(core,receiver,action,cue,**kwargs):
 if kwargs.get('disposable') is not True:raise ValueError('exclusive disposable owner required')
 cls=type(core);cache=ExternalEvaluationBackupCache()
 with _LOCK:
  original=cls.evaluation_context
  @functools.wraps(original)
  def context(self,*args,**kw):
   if self is core:
    if kw.get('strict_content') is not True or kw.get('external_backup_cache') is not None:raise ValueError('exclusive strict rollback cache required')
    kw['external_backup_cache']=cache
   return original(self,*args,**kw)
  cls.evaluation_context=context
  try:
   probe=native.run_probe(core,receiver,action,cue,**kwargs)
   return probe,dict(hits=cache.hits,misses=cache.misses,bytes_written=cache.bytes_written)
  finally:
   cls.evaluation_context=original;cache.close()
