"""Wave5 research-only transactional dose helper; historical Blue07/08 unchanged."""
import math
from dose import DoseLedger,key,req
from content_dose import ContentLedger

def checked_offer(ledger,group,v):
    control=ledger.control.get(group,0.)+v
    actual=ledger.actual.get(group,0.)
    req(math.isfinite(control) and math.isfinite(actual),'finite prospective prefix')
    return max(0.,control-actual),control,actual

def checked_settle(ledger,group,v,actual,role,content=None):
    cap,control,prior=checked_offer(ledger,group,v)
    req(type(actual) in (int,float) and math.isfinite(actual) and actual>=0,'finite nonnegative actual dose')
    new=prior+actual
    req(math.isfinite(new) and new<=control+2e-5,'rounded native group prefix ceiling')
    slot=ledger.i
    result=dict(reference_slot=slot,reference_step=v,reference_prefix=control,actual_prefix=new,allowed_step=cap,role=role)
    if content is not None:result.update(group=group,content=content)
    ledger.control[group]=control;ledger.actual[group]=new;ledger.i=slot+1
    return result
class SafeDoseLedger(DoseLedger):
    def _slot(self,r):
        k=key(r);req(self.i<len(self.ref) and self.ref[self.i][0]==k,'exact reference teacher slot')
        return k[2],self.ref[self.i][1]
    def offer(self,r):
        group,v=self._slot(r);return checked_offer(self,group,v)[0]
    def settle(self,r,actual):
        group,v=self._slot(r);return checked_settle(self,group,v,actual,group)
class SafeContentLedger(ContentLedger):
    def offer(self,r):
        group,v,_=self.slot(r);return checked_offer(self,group,v)[0]
    def settle(self,r,actual):
        group,v,content=self.slot(r);return checked_settle(self,group,v,actual,r['role'],content)
