"""Externally pinned independent compact source + archived mathematical credit recovery."""
from dataclasses import dataclass
import weakref,threading,time
import torch
from native_flat_scope import require,t_sha
from transition_palette_archive import _parse
from fast_compact_tdr import E,fast_pin
from sparse_credit_ledger import full_digest,recover
from native_credit_ledger import load
@dataclass(frozen=True)
class CompactPalette:
    encoder:object;thread:int;source_sha:str;archive_sha:str;ids:tuple;transition_sha:str;full_W_sha:str;base:torch.Tensor
    def check(self,e,expected):
      require(type(e)is E and self.encoder()is e and threading.get_ident()==self.thread and expected==self.archive_sha and fast_pin(e)==self.source_sha and self.base.shape==(256,50257)and self.base.dtype==torch.float32 and self.base.is_contiguous()and t_sha(self.base)==self.transition_sha,'exact current compact source owner and bytes')
def load_compact(path,e,expected):
    p,h=_parse(path,e,expected);require(len(h['ids'])==50257 and tuple(h['ids'])==tuple(sorted(e.id_to_token)),'exact full native source token inventory')
    v=p.decode(0,50257);require(t_sha(v)==h['transition_sha'],'exact compact palette value')
    c=torch.empty(0,dtype=torch.int64);w=torch.empty((516,0),dtype=torch.float32)
    require(full_digest(v,c,w)==h['full_W_sha'] and fast_pin(e)==h['source'],'exact streamed full W source digest')
    z=CompactPalette(weakref.ref(e),threading.get_ident(),h['source'],expected,tuple(h['ids']),h['transition_sha'],h['full_W_sha'],v);z.check(e,expected);return z
def recover_pair(e,palette_path,palette_pin,credit_path,credit_pin,*,parent_source_sha,actual_source_sha,initial_W_sha,phase_pins):
    require(type(phase_pins)is tuple and len(phase_pins)==3,'explicit external exact phase pins')
    t=time.perf_counter();l=load(credit_path,credit_pin);credit_s=time.perf_counter()-t
    require(l.archive_sha==parent_source_sha and l.source_sha==actual_source_sha and l.initial_sha==initial_W_sha and (l.A_sha,l.B1_sha,l.B3_sha)==phase_pins,'exact paired external source, original report and phase commitments')
    t=time.perf_counter();p=load_compact(palette_path,e,palette_pin);palette_s=time.perf_counter()-t
    require(p.full_W_sha==initial_W_sha,'exact paired palette initial W proof')
    t=time.perf_counter();snapshots,stats=recover(p.base,l);replay_s=time.perf_counter()-t;p.check(e,palette_pin)
    return p,snapshots,dict(palette_s=palette_s,credit_s=credit_s,replay_s=replay_s,**stats)
