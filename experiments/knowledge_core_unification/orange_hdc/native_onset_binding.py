"""Experimental native physical ONSET signed transition code, no source/target labels."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
import torch.nn.functional as F
from native_flat_scope import require,t_sha
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
class SignedOnset:
    def __init__(self,loop):
      require(type(loop)is CoincidenceLanguageLoop and loop.d_features==516 and loop.architecture_id=='mesh-coincidence-v1-64x2-history'and loop.trace_control=='native'and loop._active_role_aligned_trace is None,'reviewed exact native signed onset owner')
      self.loop=loop;self.enabled=True;self.rows=[];self.counts=dict(changed=0,eventless=0,later=0,disabled=0);self.basis_sha=t_sha(loop.mesh_vector_encoder)
    @contextmanager
    def scope(self):
      L=self.loop;original=CoincidenceLanguageLoop.cortical_features
      def features(owner,out,mode=None):
        raw=original(owner,out,mode)
        if owner is not L:return raw
        require(t_sha(L.mesh_vector_encoder)==self.basis_sha,'exact frozen physical transition basis')
        if not self.enabled:self.counts['disabled']+=1;return raw
        if not out.language_onset:self.counts['later']+=1;return raw
        if not L.last_spike_nonzero:self.counts['eventless']+=1;return raw
        require((mode or L.mode)=='normal'and L._active_role_aligned_trace is None and raw.dtype==torch.float32 and raw.shape==(516,),'actual native ONSET mode and physical geometry')
        E=L.mesh_vector_encoder.reshape(-1,128,L.mesh_vector_dim).sum(0);u=raw[:64];z=torch.cat((u,torch.zeros_like(u)))@E
        b=F.normalize(z.square(),dim=0);require(torch.equal(raw[128:384].view(torch.int32),b.view(torch.int32)),'actual original exact native onset transition')
        signed=F.normalize(z,dim=0);require(abs(float(signed.norm())-float(b.norm()))<1e-6,'same actual transition block norm')
        new=raw.clone();new[128:384]=signed;L.last_feature_norm=float(new.norm().item());self.counts['changed']+=1
        if len(self.rows)<4096:self.rows.append(dict(ticks=[f.tick_id for f in out.zone_event_frames],raw_transition_sha=t_sha(b),signed_transition_sha=t_sha(signed),raw_norm=float(b.norm()),signed_norm=float(signed.norm()),no_source_or_target_input=True))
        return new
      with patch.object(CoincidenceLanguageLoop,'cortical_features',features):yield self
