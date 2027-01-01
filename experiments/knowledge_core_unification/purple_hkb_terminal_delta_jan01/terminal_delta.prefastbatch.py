"""Reuse terminal proof only with actual complete unchanged issued page+source slot."""
from types import MappingProxyType
from dataclasses import dataclass
from experiments.knowledge_core_unification.hkb.contract import require,encode
from experiments.knowledge_core_unification.purple_hkb_delta_issuance_jan01.issuance import page_seal,policy
from experiments.knowledge_core_unification.purple_hkb_delta_issuance_jan01.directory import seal,lookup,descriptor
from snapshot_graph import GraphSnapshot,fullkey,relevant,edge_record,terminal_record,size
from panel import TERM
from factor import sha

@dataclass(frozen=True)
class Provenance:
 page:object
 page_pin:str
 slot:object


@dataclass(frozen=True)
class CachePin:
 page_pin:str
 slot_proof:str
 source_proof_sha:str
 flat_sha:str
 geometry_sha:str

def issue_cache_pin(k,cached,slot):
 if slot is None:return None
 flat,geom,proof=cached
 if flat is None or geom is None or proof.get('status')!='observed' or proof.get('geometry_status')!='recovered':return None
 require(tuple(proof['key'])==k and proof['geometry_proof']==slot.slot.proof and sha(proof['pins'])==slot.slot.proof and flat.mask==geom.mask==slot.slot.mask and sha(flat.rows)==proof['paired_sha'],'unqualified cached source/geometry proof')
 return CachePin(slot.page_pin,slot.slot.proof,sha(proof),sha(flat.rows),sha(geom.rows))

def inventory(body):
 """Complete current verified slot inventory; no caller page digest trusted."""
 body._source_ready();st=body._state();g=body.gate;issued=g.issued;require(issued.current() and st==(issued.epoch,issued.generation,seal(issued.root)),'stale/incomplete page issuance');by={};pages={}
 for page in issued.pages:
  old=g._page_pins.get(id(page));require(old is not None and old[0] is page,'unissued page identity');pin=page_seal(page);require(pin==old[1],'page seal mismatch');pages[id(page)]=(page,pin)
  for slot in page.slots:
   require(slot.key not in by and lookup(issued.root,slot.key)==descriptor(slot),'duplicate or foreign issued slot');by[slot.key]=Provenance(page,pin,slot)
 require(len(by)==issued.count and len(pages)==len(g._page_pins) and body._state()==st,'incomplete slot roster');return issued,by,pages

def can_reuse(k,cached,old,new,affected,cache_pin):
 """Exact sufficient condition, not numerical inference or source reconstruction."""
 if k[:-1] in affected or cached is None or old is None or new is None or cache_pin is None:return False
 if old.page is not new.page or old.page_pin!=new.page_pin or old.slot!=new.slot:return False
 flat,geom,proof=cached
 if flat is None or geom is None or proof.get('status')!='observed' or proof.get('geometry_status')!='recovered':return False
 return cache_pin.page_pin==old.page_pin and cache_pin.slot_proof==old.slot.proof and cache_pin.source_proof_sha==sha(proof) and cache_pin.flat_sha==sha(flat.rows) and cache_pin.geometry_sha==sha(geom.rows) and tuple(proof['key'])==k and proof['geometry_proof']==old.slot.proof==new.slot.proof and sha(proof['pins'])==old.slot.proof and flat.mask==geom.mask==old.slot.mask and sha(flat.rows)==proof['paired_sha']

class TerminalDelta(GraphSnapshot):
 def __init__(self,body,scope):
  super().__init__(body,scope);self._set_inventory(inventory(body));self._pin_cache();self.current()
 def _set_inventory(self,inv):
  issued,by,pages=inv;self.slot_index=by if isinstance(by,MappingProxyType) else MappingProxyType(dict(by));self.page_index=pages if isinstance(pages,MappingProxyType) else MappingProxyType(dict(pages));self._slot_issue=(issued,self.slot_index,self.page_index)
 def _pin_cache(self):
  self.cache_pins=MappingProxyType({k:p for k,v in self.terminals.items() if (p:=issue_cache_pin(k,v,self.slot_index.get(k))) is not None});self._issued_cache_pins=self.cache_pins
 def current(self):
  super().current()
  if hasattr(self,'_slot_issue'):
   require(self._slot_issue[0] is self.body.gate.issued and self.slot_index is self._slot_issue[1] and self.page_index is self._slot_issue[2] and self.cache_pins is self._issued_cache_pins,'stale or changed issued slot inventory')
 def _next_inventory(self,before,after):
  # Same M generation/directory is not sufficient alone: require current
  # complete Gate issuance, every actual page object and trusted seal identical,
  # exact slot count/policy. Only then keep immutable prior slot map metadata.
  g=self.body.gate;issued=g.issued;require(issued.current() and after==(issued.epoch,issued.generation,seal(issued.root)),'stale current issuance')
  if before[1:]==after[1:] and len(issued.pages)==len(self.page_index)==len(g._page_pins) and issued.count==len(self.slot_index) and policy(issued.memory)==policy(self._slot_issue[0].memory):
   ok=True;seen=set()
   for page in issued.pages:
    prior=self.page_index.get(id(page));actual=g._page_pins.get(id(page));ok &= id(page) not in seen and prior is not None and actual is not None and prior[0] is page and actual[0] is page and prior[1]==actual[1];seen.add(id(page))
   if ok:return (issued,self.slot_index,self.page_index),True
  return inventory(self.body),False
 def _refresh(self,before,after,affected):
  require(before==self.state,'stale source');require(self.slot_index is self._slot_issue[1] and self.page_index is self._slot_issue[2] and self.cache_pins is self._issued_cache_pins,'untrusted previous slot inventory');old_issue=self._slot_issue[0];require(old_issue.epoch==before[0] and old_issue.generation==before[1] and seal(old_issue.root)==before[2],'old slot provenance state mismatch');inv,fast_inventory=self._next_inventory(before,after);issued,new_slots,new_pages=inv;require(issued.gate is old_issue.gate and policy(issued.memory)==policy(old_issue.memory)==self.body.gate.policy,'foreign memory policy')
  roster=set(self.roster);edges=dict(self.edges);terms=dict(self.terminals);geom_changed=before[1:]!=after[1:];refresh_edges=0;refresh_terms=0;reused_terms=0;absent=dict(self.absent);changed_keys=[];pins=dict(self.cache_pins);rebind=geom_changed or not fast_inventory
  for p in sorted(affected):
   k=fullkey(p);absent.pop(k,None)
   if self.body.gate.incidence.postings.get(p):
    roster.add(p)
    if p[3]==TERM:
     if not rebind:terms[k]=terminal_record(self.body,k);refresh_terms+=1;changed_keys.append(k)
    else:edges[k]=edge_record(self.body,k);refresh_edges+=1
   else:roster.discard(p);edges.pop(k,None);terms.pop(k,None);pins.pop(k,None)
  if rebind:
   updated={};newpins={}
   for p in sorted(roster):
    if p[3]!=TERM:continue
    k=fullkey(p);prior=terms.get(k)
    if can_reuse(k,prior,self.slot_index.get(k),new_slots.get(k),affected,self.cache_pins.get(k)):updated[k]=prior;newpins[k]=self.cache_pins[k];reused_terms+=1
    else:
     updated[k]=terminal_record(self.body,k);refresh_terms+=1;changed_keys.append(k);pnew=issue_cache_pin(k,updated[k],new_slots.get(k))
     if pnew is not None:newpins[k]=pnew
   terms=updated;pins=newpins
   for k in list(absent):
    if k[3]==TERM:del absent[k]
  else:
   for k in changed_keys:
    pnew=issue_cache_pin(k,terms[k],new_slots.get(k));pins.pop(k,None)
    if pnew is not None:pins[k]=pnew
  reused_pages=sum(pid in self.page_index and self.page_index[pid][0] is p and self.page_index[pid][1]==pin for pid,(p,pin) in new_pages.items())
  self.reads+=refresh_edges;self.terminal_reads+=refresh_terms;self.roster=roster;self.edges=edges;self.terminals=terms;self.absent=MappingProxyType(absent);self._issued_absent=self.absent;self.state=after;self._set_inventory(inv);self._seal();self.cache_pins=MappingProxyType(pins);self._issued_cache_pins=self.cache_pins;self.current();return dict(before=before,after=after,affected=len(affected),refresh_edges=refresh_edges,refresh_terminals=refresh_terms,reused_terminals=reused_terms,geometry_changed=geom_changed,fast_same_page_inventory=fast_inventory,page_count=len(new_pages),reused_pages=reused_pages,changed_pages=len(new_pages)-reused_pages,slot_count=len(new_slots),changed_terminal_keys=[sha(k) for k in changed_keys])
 def memory(self):
  x=super().memory();# count reference/provenance metadata only, not owner page signal bytes
  x.update(slot_provenance_entries=len(self.slot_index),page_provenance_entries=len(self.page_index),slot_key_pin_bytes=sum(len(encode((k,p.page_pin,p.slot.mask,p.slot.proof))) for k,p in self.slot_index.items()),page_pin_bytes=len(self.page_index)*32,cache_pin_entries=len(self.cache_pins),cache_pin_raw_digest_bytes=len(self.cache_pins)*5*32);return x
