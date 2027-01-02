"""Read-only augmentation of the experimental ReceiverAdapter receipts.
Expected OU statistics use captured pre-state and applied g_tree; no realized
innovation is included in the expectation. Scope restored after qualification.
"""
from contextlib import contextmanager
import torch
from blue_contact_native.upstream.native_adapter import array
from expected_physiology import distribution
from receiver_adapter import ReceiverAdapter
class DistributionReceiver(ReceiverAdapter):
 def events(self,row,diag):
  records=super().events(row,diag)
  for z,r in records.items():
   actual=diag[(row['tick'],z)];col=self.owner.moe_cortex.columns[z];g=torch.as_tensor(actual['g_tree'],device=col.pyr.noise.device)
   _,mean,sd,_=distribution(self.pre[z],g);r['expected_margin']=array(mean).reshape(-1);r['expected_sd']=array(sd).reshape(-1)
  return records
@contextmanager
def scoped_distribution_receipts():
 import native_acquisition
 old=native_acquisition.ReceiverAdapter;native_acquisition.ReceiverAdapter=DistributionReceiver
 try:yield
 finally:native_acquisition.ReceiverAdapter=old
