"""Additive G13c v2 source-packet byte/occurrence validation. No policy change."""
from __future__ import annotations
import base64,contextlib
from source_protocol_common import canonical,sha,require
from chronological_source_protocol import parse
from source_qualified_dedup import G13cScope,source_keys

def verify_bpe(raw,b):
 ids=b['ids'];pieces=[base64.b64decode(x,validate=True)for x in b['pieces_b64']];require(type(ids)is list and len(ids)>0 and all(type(i)is int and i>=0 for i in ids)and len(ids)==len(pieces)==len(b['bounds']),'exact ordered BPE inventory');require(sha(canonical(ids).encode())==b['ids_sha'] and b''.join(pieces)==b' '+raw,'actual BPE ID hash and exact source byte reconstruction');pos=0
 for piece,bound in zip(pieces,b['bounds']):
  require(len(piece)>0 and list(bound)==[pos,pos+len(piece)],'exact ordered contiguous BPE byte bounds');pos+=len(piece)
 return dict(ids_sha=b['ids_sha'],receipt_sha=sha(canonical(b).encode()),bytes_sha=sha(b' '+raw))

def verify_span(raw,b,parsed,packet):
 a,z=parsed['start'],parsed['end'];require(type(a)is int and type(z)is int and 0<=a<z<=len(raw),'fresh parser nonempty exact span');literal=raw[a:z].decode('utf-8','strict');require(literal==parsed['literal'] and all(packet[k]==parsed[k]for k in ('start','end','literal')),'packet span equals fresh parser byte coordinates/literal');sites=[i for i,(l,r)in enumerate(b['bounds'])if l<z+1 and r>a+1];require(sites and packet['sites']==sites and packet['ids']==[b['ids'][i]for i in sites],'ordered exact parser byte occurrence BPE witness');return dict(start=a,end=z,literal_sha=sha(raw[a:z]),sites=sites,ids_sha=sha(canonical(packet['ids']).encode()))

def v2_source_receipt(source):
 keys=source_keys(source);raw=source['raw'].encode();f=parse(raw);full=verify_bpe(raw,source['bpe']);events=[]
 require(len(source['events'])==2,'exact two packet events');
 for i,(e,s)in enumerate(zip(f['events'],source['events'])):
  require(s['position']==e['position']==i and s['template']==e['template'],'exact ordered event position/template');cl=verify_span(raw,source['bpe'],e['span'],s['span']);label=verify_span(raw,source['bpe'],e['label'],s['label']);context=verify_span(raw,source['bpe'],e['context'],s['context']);require(cl['start']<=label['start']<label['end']<=cl['end'],'label within exact literal clause')
  cr=raw[cl['start']:cl['end']];stand=verify_bpe(cr,s['standalone_expected_bpe']);a,z=label['start']-cl['start'],label['end']-cl['start'];st=s['standalone_expected_bpe'];sites=[j for j,(l,r)in enumerate(st['bounds'])if l<z+1 and r>a+1];require(sites and cr[a:z]==raw[label['start']:label['end']],'exact standalone label byte overlap')
  parts={}
  for role,fields in e['participants'].items():
   parts[role]={k:verify_span(raw,source['bpe'],v,s['participants'][role][k])for k,v in fields.items()}
  events.append(dict(position=i,key_sha=sha(keys[i].encode()),clause=cl,label=label,context=context,participants=parts,standalone_bpe=stand,standalone_label_sites=sites,standalone_label_ids_sha=sha(canonical([st['ids'][j]for j in sites]).encode())))
 q=verify_span(raw,source['bpe'],f['query']['span'],source['query']['span']);qm=verify_span(raw,source['bpe'],f['query']['marker'],source['query']['marker']);qb=verify_bpe(raw[q['start']:q['end']],source['query']['standalone_expected_bpe']);require(events[0]['clause']['end']<events[1]['clause']['start']and events[1]['clause']['end']<q['start'],'exact source ordered non-overlap events/query');out=dict(source_sha=source['raw_sha'],full_bpe=full,events=events,query=q,query_marker=qm,query_bpe=qb,scope='independent parser byte/ordered occurrence certificate; actual native BPE preflight still required');out['receipt_sha']=sha(canonical(out).encode());return out

def verify_offline_inventory(rows,bpe):
 """Independent exact token ID→byte mappings and re-encoding, before any owner."""
 out=[]
 for source in rows:
  r=v2_source_receipt(source);raw=source['raw'].encode();require(canonical(bpe.encode(raw))==canonical(source['bpe']),'exact independent full BPE re-encoding');
  for e in (*source['events'],source['query']):require(canonical(bpe.encode(e['span']['literal'].encode()))==canonical(e['standalone_expected_bpe']),'exact independent standalone BPE re-encoding')
  out.append(r)
 return dict(source_count=len(out),source_receipts=out,inventory_sha=sha(canonical(out).encode()),tokenizer_pins=bpe.pins)

class G13cV2Scope(G13cScope):
 def __init__(self,core,source,ledger,emit,mode='stock'):
  self.v2_receipt=v2_source_receipt(source);super().__init__(core,source,ledger,emit,mode)
 @contextlib.contextmanager
 def scope(self):
  self.log('g13c_v2_source_span',intervention=self.g13c_mode,receipt=self.v2_receipt)
  with super().scope()as w:yield w

def optional_dedup_scope_v2(core,source,ledger,emit,mode='source_qualified'):
 @contextlib.contextmanager
 def cm():
  try:v2_source_receipt(source)
  except (RuntimeError,KeyError,IndexError,TypeError,ValueError,AttributeError)as e:emit(dict(stage='g13c_v2_no_scope',reason=str(e),intervention=mode));yield None;return
  with G13cV2Scope(core,source,ledger,emit,mode).scope()as w:yield w
 return cm()
