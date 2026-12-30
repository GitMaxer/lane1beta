"""G13d exact actual event-clause ref/mass preservation, clean per-facet shams.
Only existing source token occurrences, no answer, target, added synthetic IDs or row selection.
"""
from __future__ import annotations
import base64,contextlib,functools,threading
from dataclasses import dataclass
from source_protocol_common import canonical,sha,require
from source_qualified_dedup_v2 import v2_source_receipt,verify_bpe
from chronology_native_bridge import hook,tensor,digest
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
MODES=('stock','common_base','ref','ref_sham','mass','mass_sham','full_descriptive')
@dataclass(frozen=True)
class ClauseWitness:
 raw:str
 ids:tuple
 pieces:tuple
 ref:tuple
 mass:tuple
 @property
 def sha(self):return sha(self.raw.encode())

def witness(raw,bpe,ref_spans,mass_spans):
 verify_bpe(raw.encode(),bpe);bounds=bpe['bounds'];
 def sites(spans):
  require(spans and all(0<=a<z<=len(raw.encode())for a,z in spans),'exact source literal observed field spans');q={i for i,(l,r)in enumerate(bounds)if any(l<z+1 and r>a+1 for a,z in spans)};require(q and all(any(l<z+1 and r>a+1 for l,r in bounds)for a,z in spans),'each protected source occurrence exists');return tuple(sorted(q))
 refs=sites(ref_spans);mass=sites(mass_spans);require(not set(refs)&set(mass),'independent typed BPE occurrence axes');return ClauseWitness(raw,tuple(bpe['ids']),tuple(base64.b64decode(v,validate=True)for v in bpe['pieces_b64']),refs,mass)

def registry(parent,event=None):
 """Independent exact v2 parser/span receipts for parent full source before any hook."""
 v2_source_receipt(parent)
 def build(e):
  raw=e['span']['literal'];off=e['span']['start'];p=e['participants'];r=[(v['ref']['start']-off,v['ref']['end']-off)for v in p.values()];m=[(v['mass']['start']-off,v['mass']['end']-off)for v in p.values()];return witness(raw,e['standalone_expected_bpe'],r,m)
 if event is not None:
  i=event['position'];require(i in(0,1)and event['parent_source']==parent['source_id']and event['source_event']==parent['events'][i]and event['raw']==parent['events'][i]['span']['literal']and event['standalone_bpe']==parent['events'][i]['standalone_expected_bpe']and sha(event['raw'].encode())==event['raw_sha']and event['event_key']==canonical(parent['ordered_events'][i]),'exact standalone source event belongs to parent literal span/key');w=build(parent['events'][i]);return w,{w.raw:w}
 clauses=[build(e)for e in parent['events']];r=[(v['ref']['start'],v['ref']['end'])for e in parent['events']for v in e['participants'].values()];m=[(v['mass']['start'],v['mass']['end'])for e in parent['events']for v in e['participants'].values()];full=witness(parent['raw'],parent['bpe'],r,m);d={w.raw:w for w in (*clauses,full)};require(len(d)==3,'two distinct source clauses and full source');return full,d

def choose_clean(w,selected,mode):
 require(mode in MODES,'fixed source typed filter mode');selected=list(selected);stock=[i for i,t in enumerate(w.ids)if t in set(selected)];require([w.ids[i]for i in stock]==selected,'exact native lexical stock occurrence list');all_prot=set(w.ref)|set(w.mass);clean=set(range(len(w.ids)))-set(stock)-all_prot;facet='both'if mode=='full_descriptive'else'mass'if mode.startswith('mass')else'ref';sites=all_prot if facet=='both'else set(w.mass if facet=='mass'else w.ref);missing=sorted(sites-set(stock));sham=[];pool=set(clean)
 for i in missing:
  if not pool:break
  j=min(pool,key=lambda k:(abs(k-i),k));pool.remove(j);sham.append(j)
 qualified=len(sham)==len(missing)and bool(missing);extra=[];status='stock'if mode=='stock'else'common_lexical_base'if mode=='common_base'else'no_missing'if not missing else'clean_pair_qualified'if qualified else'unmatched_clean_budget'
 if mode=='full_descriptive':extra=missing;status='descriptive_no_clean_same_dose_claim'
 elif mode not in ('stock','common_base')and qualified:extra=sham if mode.endswith('_sham')else missing
 actual_sites=sorted(set(stock)|set(extra));out=[w.ids[i]for i in actual_sites];require(len(actual_sites)==len(set(actual_sites))and all(i not in all_prot for i in sham),'clean sham uses no protected ref or mass positions');return out,dict(mode=mode,facet=facet,status=status,source_sha=w.sha,stock_sites=stock,ref_sites=list(w.ref),mass_sites=list(w.mass),missing=missing,clean_pool=sorted(clean),matched_sham_sites=sham,added_sites=extra,actual_sites=actual_sites,stock_ids=selected,actual_ids=out,stock_count=len(stock),actual_count=len(actual_sites))

class EventClauseFilterScope:
 """Enter beneath ChronologyScope/G13cV2Scope, above actual cap observer.
 Do NOT hook compute_clause_attractor_poles (native exact method remains authoritative).
 """
 def __init__(self,core,parent,mode,emit,event=None):
  self.core=core;self.mode=mode;self.emit=emit;self.full,self.registry=registry(parent,event);self.seen={};self.active=False;self.thread=None;require(mode in MODES,'fixed source typed filter mode');self.by_ids={w.ids:w for w in self.registry.values()};require(len(self.by_ids)==len(self.registry),'exact disjoint literal BPE witness')
 def own(self):require(self.thread==threading.get_ident(),'exact thread scoped source filter')
 def log(self,stage,**kw):self.emit(dict(stage=stage,mode=self.mode,full_source_sha=self.full.sha,**kw))
 def actual(self,raw,ids):
  w=self.registry[raw];pieces=tuple(bytes(_GPT2_BYTE_DECODER[c]for c in self.core._id_to_token_raw[t])for t in ids);require(tuple(ids)==w.ids and pieces==w.pieces and b''.join(pieces)==b' '+raw.encode(),'exact actual native token byte mapping');self.seen[w.sha]=w
 def fallback_base(self,w):
  p_strip=" .,!?;:'()[]{}"+chr(34);c=self.core;return [t for t in w.ids if len(c.decode_token(t).strip(p_strip))>=4 and c.decode_token(t).strip(p_strip).lower()not in c.CONTENT_STOP]or list(w.ids)
 def selected(self,w,ids,point):
  require(self.seen.get(w.sha)is w,'actual literal source was encoded by native owner');native=list(ids);base=native if self.mode=='stock'else self.fallback_base(w);nsite=[i for i,t in enumerate(w.ids)if t in set(native)];bsite=[i for i,t in enumerate(w.ids)if t in set(base)];require([w.ids[i]for i in nsite]==native and [w.ids[i]for i in bsite]==base and set(bsite)<=set(nsite),'actual common native fallback base subset of primary native lexical occurrences');z,r=choose_clean(w,base,self.mode);self.log('g13d_filter',point=point,native_stock_ids=native,native_stock_sites=nsite,native_stock_count=len(native),common_base_ids=base,common_base_sites=bsite,removed_native_sites=sorted(set(nsite)-set(bsite)),**{k:v for k,v in r.items()if k!='mode'});return z
 @contextlib.contextmanager
 def scope(self):
  c=self.core;ro=c.dendritic_plateau_readout;self.thread=threading.get_ident();pr=c._prepare_language_query;enc=c.encode_text;cl=c.clause_content_ids;st=c.compute_stimulus_vec64;addr=c.ca3_sdr_address;sdr=ro._compute_cortical_sdr2048;p_strip=" .,!?;:'()[]{}"+chr(34)
  stock4=self.fallback_base(self.full)
  @functools.wraps(enc)
  def encode(raw,*a,**kw):
   self.own();z=enc(raw,*a,**kw)
   if raw in self.registry:self.actual(raw,z)
   return z
  @functools.wraps(pr)
  def prepare(raw,q,*a,**kw):
   self.own();require(raw==self.full.raw and not self.active,'exact active literal prepare source');self.active=True
   try:return pr(raw,q,*a,**kw)
   finally:self.active=False
  @functools.wraps(cl)
  def content(ids,*a,**kw):
   self.own();z=cl(ids,*a,**kw);w=self.by_ids.get(tuple(ids));return self.selected(w,z,'primary_clause')if self.active and w is not None and(w is not self.full or len(self.registry)==1)else z
  @functools.wraps(st)
  def stimulus(ids,*a,**kw):
   self.own();given=list(ids);out=self.selected(self.full,given,'fallback_stimulus')if self.active and given==stock4 else ids;z=st(out,*a,**kw)
   if self.active:self.log('g13d_actual_stimulus',input_ids=given,delivered_ids=list(out),q=tensor(z))
   return z
  @functools.wraps(addr)
  def address(raw,ids,*a,**kw):
   self.own();z=self.selected(self.full,ids,'fallback_sdr')if self.active and raw==self.full.raw and list(ids)==stock4 else ids;return addr(raw,z,*a,**kw)
  @functools.wraps(sdr)
  def actual_sdr(ids,*a,**kw):
   self.own();z=sdr(ids,*a,**kw)
   if self.active:self.log('g13d_actual_sdr',delivered_ids=list(ids),sdr_sha=digest(z))
   return z
  try:
   with contextlib.ExitStack()as stack:
    for o,n,f in ((c,'encode_text',encode),(c,'_prepare_language_query',prepare),(c,'clause_content_ids',content),(c,'compute_stimulus_vec64',stimulus),(c,'ca3_sdr_address',address),(ro,'_compute_cortical_sdr2048',actual_sdr)):stack.enter_context(hook(o,n,f))
    yield self
  finally:self.thread=None;require(not self.active,'no leaked event filter source scope')
