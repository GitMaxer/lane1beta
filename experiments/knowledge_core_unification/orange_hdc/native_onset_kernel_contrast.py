"""Experimental causal contrast of native ONSET square, magnitude and orientation."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
import torch.nn.functional as F
from native_flat_scope import require,t_sha
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
MODES=('raw_square','absolute_linear','signed_linear')  # original HDC221 protocol
FACTORIAL_MODES=MODES+('signed_square',)
class OnsetKernelContrast:
    def __init__(self,loop,kernel):
        require(kernel in FACTORIAL_MODES and type(loop)is CoincidenceLanguageLoop and loop.d_features==516 and loop.architecture_id=='mesh-coincidence-v1-64x2-history'and loop.trace_control=='native'and loop._active_role_aligned_trace is None,'reviewed native onset contrast owner/mode')
        self.loop=loop;self.kernel=kernel;self.basis_sha=t_sha(loop.mesh_vector_encoder);self.rows=[]
        self.enabled=True;self.counts=dict(onset=0,later=0,eventless=0,disabled=0)
    @contextmanager
    def scope(self):
        L=self.loop;original=CoincidenceLanguageLoop.cortical_features
        def features(owner,out,mode=None):
            raw=original(owner,out,mode)
            if owner is not L:return raw
            require(t_sha(L.mesh_vector_encoder)==self.basis_sha,'frozen actual transition encoder')
            if not self.enabled:self.counts['disabled']+=1;return raw
            if not out.language_onset:self.counts['later']+=1;return raw
            if not L.last_spike_nonzero:self.counts['eventless']+=1;return raw
            require((mode or L.mode)=='normal'and L._active_role_aligned_trace is None and raw.dtype==torch.float32 and raw.shape==(516,),'actual native normal ONSET geometry')
            E=L.mesh_vector_encoder.reshape(-1,128,L.mesh_vector_dim).sum(0)
            u=raw[:64];z=torch.cat((u,torch.zeros_like(u)))@E
            sq=F.normalize(z.square(),dim=0);require(torch.equal(raw[128:384].view(torch.int32),sq.view(torch.int32)),'exact stock squared physical transition')
            signed=F.normalize(z,dim=0);absolute=F.normalize(z.abs(),dim=0)
            signed_square=F.normalize(z*z.abs(),dim=0)
            require(torch.equal(signed_square.abs().view(torch.int32),sq.view(torch.int32)),'signed-square absolute value exactly stock square')
            v={'raw_square':sq,'absolute_linear':absolute,'signed_linear':signed,'signed_square':signed_square}[self.kernel]
            require(abs(float(v.norm())-float(sq.norm()))<1e-6,'matched actual transition norm')
            new=raw if self.kernel=='raw_square'else raw.clone()
            if new is not raw:
                new[128:384]=v;L.last_feature_norm=float(new.norm())
            require(torch.equal(raw[:128],new[:128])and torch.equal(raw[384:],new[384:]),'all nontransition coordinates exact')
            self.counts['onset']+=1
            if len(self.rows)<4096:self.rows.append(dict(ticks=[f.tick_id for f in out.zone_event_frames],raw_feature=t_sha(raw),feature=t_sha(new),raw_transition=t_sha(sq),unsigned_transition=t_sha(absolute),signed_transition=t_sha(signed),abs_of_signed=t_sha(signed.abs()),signed_square=t_sha(signed_square),abs_of_signed_square=t_sha(signed_square.abs()),applied=t_sha(v),max_abs_relation_error=float((absolute-signed.abs()).abs().max()),raw_norm=float(sq.norm()),applied_norm=float(v.norm()),raw_returned=new is raw,no_source_or_target_input=True))
            return new
        with patch.object(CoincidenceLanguageLoop,'cortical_features',features):yield self
