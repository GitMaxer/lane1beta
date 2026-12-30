"""G13c source-qualified exception to actual first-clause duplicate rejection.
No row lookup to select, no weight, q, output, or global threshold changes.
Prospective disposable owner hook; exact native method and witness scope source pin.
"""
from __future__ import annotations
import contextlib,inspect,textwrap,types
import torch
from chronology_native_bridge import ChronologyScope,hook,tensor,digest
from chronological_source_protocol import parse,semantic_event
from source_protocol_common import canonical,sha,require
from event_only_admission import EventLedger
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
NATIVE_STOCK=.88
FIXED_CONTROL=.985  # local first-clause only; existing writer merge criterion, no held tuning
MODES=('stock','source_qualified','fixed_threshold','order_sham','deranged_authority')
NATIVE_PRED='if not any(float(torch.dot(p_vec, ex).item()) > 0.88 for _, _, ex in chosen_with_phase):'
WITNESS_PRED='or float(torch.dot(z[0],z[1]))>.88:'

def source_keys(source):
 raw=source['raw'].encode();require(sha(raw)==source['raw_sha'],'exact source bytes');frame=parse(raw);spans=[e['span']for e in frame['events']];require(0<=spans[0]['start']<spans[0]['end']<spans[1]['start']<spans[1]['end']<=len(raw),'literal non-overlap order')
 keys=[canonical(semantic_event(e))for e in frame['events']];require(keys==[canonical(x)for x in source['ordered_events']]and keys[0]!=keys[1],'exact distinct source event keys');return keys

def genuine(scope,ledger,left,right,phase_left=None,phase_right=None,deranged=False):
 """Authority can only veto preservation of objects returned by actual cleanup."""
 try:
  require(scope.canonical_ok and scope.full_bpe_ok,'actual canonical/full BPE')
  keys=source_keys(scope.source);a,b=scope.auth(left),scope.auth(right);require(a is not None and b is not None,'actual unique live cleanup objects');require(a['row']!=b['row'] and not torch.equal(left,right),'distinct row/bytes');require({a['ordinal'],b['ordinal']}=={0,1},'two literal event clauses only');require((phase_left is None or a['ordinal']==phase_left)and(phase_right is None or b['ordinal']==phase_right),'actual native clause phase/order');require(all(p['protected']['fields']['label']['complete'] for p in (a,b)),'actual retained distinct event evidence');require(ledger.sha()==scope.g13c_ledger_sha,'unchanged source observation authority');checkkeys=keys[::-1]if deranged else keys
  require(all(ledger.authority(p['row'],checkkeys[p['ordinal']]) and sum(v=={checkkeys[p['ordinal']]}for v in ledger.rows.values())==1 for p in (a,b)),'exact singleton source event row authority');return True,'actual_distinct_observed_events'
 except (RuntimeError,KeyError,IndexError,TypeError,ValueError,AttributeError)as e:return False,str(e)

def compile_scoped(original,needle,replacement,name):
 fn=inspect.unwrap(original);src=textwrap.dedent(inspect.getsource(fn));require(src.count(needle)==1,'exact pinned single predicate location');new=src.replace(needle,replacement,1);gl=dict(fn.__globals__);exec(compile(new,inspect.getsourcefile(fn)or'<G13c>','exec'),gl);return gl[name],sha(src.encode()),sha(new.encode())

class G13cScope(ChronologyScope):
 def __init__(self,core,source,ledger,emit,mode='stock'):
  require(mode in MODES and isinstance(ledger,EventLedger),'G13c intervention/actual source ledger');super().__init__(core,source,emit,'reverse'if mode=='order_sham'else'stock');self.g13c_mode=mode;self.ledger=ledger;self.g13c_ledger_sha=ledger.sha();source_keys(source)
 def _g13c_allow_witness(self,z,auth):
  # Audit-only acceptance of high-angle proximity, never selection/routing.
  return genuine(self,self.ledger,z[0],z[1])[0]
 def duplicate(self,tau_p,p_vec,chosen):
  for phase,sc,ex in chosen:
   dot=float(torch.dot(p_vec,ex));native=dot>NATIVE_STOCK
   if not native:continue
   yes,why=genuine(self,self.ledger,p_vec,ex,tau_p,phase,self.g13c_mode=='deranged_authority')
   if self.g13c_mode=='fixed_threshold':reject=dot>FIXED_CONTROL
   elif self.g13c_mode in ('source_qualified','order_sham','deranged_authority'):reject=not yes
   else:reject=True
   self.log('g13c_duplicate_decision',intervention=self.g13c_mode,phase=tau_p,prior_phase=phase,cosine=dot,stock_duplicate=native,actual_duplicate=reject,source_authority=yes,reason=why,candidate_sha=digest(p_vec),prior_sha=digest(ex),ledger_sha=self.g13c_ledger_sha)
   if reject:return True
  return False
 @contextlib.contextmanager
 def scope(self):
  core=self.core;stock=core.compute_clause_attractor_poles;stockfn=inspect.unwrap(getattr(stock,'__func__',stock));require(stockfn is Flat.compute_clause_attractor_poles,'exact actual native first-clause method')
  patched,base_sha,local_sha=compile_scoped(stockfn,NATIVE_PRED,'if not self._g13c_native_duplicate(tau_p, p_vec, chosen_with_phase):','compute_clause_attractor_poles')
  orig_scope=inspect.unwrap(ChronologyScope.scope);scopefn,witness_sha,witness_local=compile_scoped(orig_scope,WITNESS_PRED,'or (float(torch.dot(z[0],z[1]))>.88 and not self._g13c_allow_witness(z,auth)):', 'scope')
  # Native predicate occurs only once; secondary fallback-window duplicate logic untouched.
  # Stock also uses original native exact method and logger; no intervention.
  self.log('g13c_scope_pin',intervention=self.g13c_mode,native_source_sha=base_sha,patched_source_sha=local_sha,witness_source_sha=witness_sha,witness_patch_sha=witness_local,ledger_sha=self.g13c_ledger_sha)
  with contextlib.ExitStack()as stack:
   if self.g13c_mode!='stock':
    stack.enter_context(hook(core,'_g13c_native_duplicate',self.duplicate));stack.enter_context(hook(core,'compute_clause_attractor_poles',types.MethodType(patched,core)))
   stack.enter_context(scopefn(self));yield self
  require(self.ledger.sha()==self.g13c_ledger_sha,'exact source authority ledger restore')

@contextlib.contextmanager
def optional_dedup_scope(core,source,ledger,emit,mode='source_qualified'):
 """Malformed/unrecognized/same-event source does not install any native hook.
 Valid unknown event in a known grammar runs scoped predicate with stock dedup.
 """
 try:source_keys(source)
 except (RuntimeError,KeyError,IndexError,TypeError,ValueError,AttributeError)as e:
  emit(dict(stage='g13c_no_scope',reason=str(e),intervention=mode));yield None;return
 with G13cScope(core,source,ledger,emit,mode).scope()as w:yield w
