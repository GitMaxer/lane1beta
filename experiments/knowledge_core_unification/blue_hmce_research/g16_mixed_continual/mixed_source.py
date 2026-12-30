"""One exact literal source-only grammar dispatcher. No teacher inventory import."""
from __future__ import annotations
import source_hidden as badge
import source_property as prop
MODES=('source_cue','mixed_typed','mixed_common','mixed_deranged')
PMODE={'mixed_typed':'typed_cue','mixed_common':'common_cue_sham','mixed_deranged':'deranged_cue_sham'}
BADGE_NS='observed_badge_role'
PROPERTY_NS=('observed_property_A','observed_property_B')
def require(c,m):
 if not c:raise RuntimeError(m)
def family(raw):
 b=badge.parse(raw);p=prop.parse(raw);require(not (b is not None and p is not None),'overlapping source family grammars forbidden')
 return 'badge'if b is not None else'property'if p is not None else None
def literal(raw):
 f=family(raw)
 return badge.literal(raw)if f=='badge'else prop.literal(raw)if f=='property'else None
def source_key(s):
 f=family(s.raw);k=badge.source_key(s)if f=='badge'else prop.source_key(s)if f=='property'else None
 require(k is None or k[0]in (BADGE_NS,*PROPERTY_NS),'source-only disjoint namespace')
 return k
def source_bpe(core,s):
 f=family(s.raw);require(f is not None,'exact family actual source BPE')
 return badge.source_bpe(core,s)if f=='badge'else prop.source_bpe(core,s)
def witness(s,ids,pieces):
 f=family(s.raw);require(f is not None,'exact literal source family witness')
 return badge.witness_from_pieces(s,ids,pieces)if f=='badge'else prop.witnessed(s,ids,pieces)
def make_transport(original_badge):
 require(callable(original_badge),'exact original native badge carrier supplied')
 def transport(q,key,mode):
  require(mode in MODES and key[0]in (BADGE_NS,*PROPERTY_NS),'observed family and fixed arm')
  if key[0]==BADGE_NS:
   # Exact original source cue, not reconstructed/adapted/permuted. Every
   # family branch receives identically scoped badge policy.
   return original_badge(q,key,'source_cue')
  require(mode in PMODE,'property cannot enter A-only founding teacher')
  return prop.transport(q,key,PMODE[mode])
 return transport
def install(g11):
 g11.literal=literal;g11.source_key=source_key;g11.source_bpe=source_bpe
 g11.transport=make_transport(g11.transport);g11.ARMS=MODES
