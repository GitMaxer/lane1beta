#!/usr/bin/env python3
"""R20 fixed literal repeated categorical-transition cohort, no native owner."""
from __future__ import annotations
import argparse,itertools,json
from pathlib import Path
from source_protocol_common import OfflineBPE,canonical,sha,require
from chronological_source_protocol import parse,semantic_event
from source_qualified_dedup_v2 import verify_offline_inventory

SEED=3671
# Four disjoint participant groups per partition: each of two literal observed
# label pairs appears in both contexts. No target, hidden state or answer.
NAMES=(('Robert','Linda'),('Susan','George'),('Emily','Harry'),('Nora','Alice'),('Diana','Felix'),('Clara','Oscar'),('Helen','Frank'),('Peter','Sarah'),('Marie','Henry'),('Lucy','James'),('Paul','Anna'),('Mary','David'))
LAWS=(('copper','bronze'),('marble','velvet'))
SPLITS=('fit','cal','heldout')
BITS=tuple(itertools.product((0,1),(0,1),(0,)))

def source(group,bits,bpe):
 order,template,query=bits;require(0<=group<12 and tuple(bits)in BITS,'fixed R20 source group/view');names=NAMES[group];refs=[f'R{2*group+i:02d}'for i in(0,1)];ctx=('Dawn','Night')[(group%4)//2];labels=LAWS[group%2];objs=[f'{names[i]} ref {refs[i]} mass {3+(group%6)*2+4*i} tags {("metal","cloth")[i]} {("smooth","rough")[i]}'for i in(0,1)]
 def clause(label):return f'{ctx} file: {objs[0]} sent the {label} parcel to {objs[1]}' if template==0 else f'{ctx} file: {objs[1]} received the {label} parcel from {objs[0]}'
 cl=tuple(clause(x)for x in(labels if order==0 else labels[::-1]));raw=('; '.join((*cl,'Report the first event label in this chronological log.'))).encode();frame=parse(raw);enc=bpe.encode(raw)
 def witness(x):return bpe.span(raw,enc,x['start'],x['end'])
 def full_event(e):
  ef=dict(position=e['position'],span=witness(e['span']),template=e['template'],context=witness(e['context']),label=witness(e['label']),participants={})
  for role,fields in e['participants'].items():
   ff={k:witness(v)for k,v in fields.items()};a,z=fields['ref']['start'],fields['ref']['end'];require(raw[a-5:a]==b' ref 'and raw[a:a+1]==b'R','exact observed ref marker');ff['ref_marker']=bpe.span(raw,enc,a-4,a-1);ff['ref_prefix']=bpe.span(raw,enc,a,a+1);ff['ref_digits']=bpe.span(raw,enc,a+1,z);a=fields['mass']['start'];require(raw[a-6:a]==b' mass ','exact measured property marker');ff['mass_marker']=bpe.span(raw,enc,a-5,a-1);ff['mass_value']=ff['mass'];ef['participants'][role]=ff
  ef['standalone_expected_bpe']=bpe.encode(e['span']['literal'].encode());return ef
 events=[full_event(e)for e in frame['events']];q=frame['query'];query=dict(span=witness(q['span']),marker=witness(q['marker']),standalone_expected_bpe=bpe.encode(q['span']['literal'].encode()));ordered=[semantic_event(e)for e in frame['events']]
 return dict(source_id='r20-'+sha(raw)[:32],group=group,split=SPLITS[group//4],bits=list(bits),raw=raw.decode(),raw_sha=sha(raw),bpe=enc,events=events,query=query,ordered_events=ordered,unordered_events=sorted(ordered,key=canonical),event_label_pair=sorted(e['label']for e in ordered),ref_set=sorted(p['ref']for p in ordered[0]['participants'].values()))

def inventory(packet):
 rows=packet['rows'];index={(r['group'],*r['bits']):r for r in rows};require(len(index)==len(rows)==48,'exact compact group/order/template cohort');events=[];groups=[]
 refsets={s:set()for s in SPLITS};law_counts={s:{}for s in SPLITS}
 for g in range(12):
  views=[index[g,*k]for k in BITS];a,b,c,d=views  # [AB T0, AB T1, BA T0, BA T1]
  require(a['ordered_events']==b['ordered_events']==c['ordered_events'][::-1]==d['ordered_events'][::-1] and [e['span']['literal']for e in a['events']]==[e['span']['literal']for e in c['events']][::-1]and [e['span']['literal']for e in b['events']]==[e['span']['literal']for e in d['events']][::-1],'actual literal reverse + independent paraphrase semantics');require(len({r['raw_sha']for r in views})==4 and all(r['split']==SPLITS[g//4]and r['group']==g and r['ref_set']==a['ref_set']and r['query']['marker']['literal']=='first'for r in views),'exact same source group and query')
  law=tuple(a['event_label_pair']);context=a['ordered_events'][0]['context'];require(law==tuple(sorted(LAWS[g%2]))and context==('Dawn','Night')[(g%4)//2],'prospective repeated observed categorical relation/context');require(not refsets[a['split']]&set(a['ref_set']),'independent participant groups');refsets[a['split']].update(a['ref_set']);law_counts[a['split']][str((law,context))]=law_counts[a['split']].get(str((law,context)),0)+1
  groups.append(dict(group=g,split=a['split'],observed_label_pair=list(law),context=context,refs=a['ref_set'],source_ids=[r['source_id']for r in views]))
  for i,e in enumerate(a['events']):
   raw=e['span']['literal'];key=canonical(a['ordered_events'][i]);events.append(dict(source='event-'+sha(raw.encode())[:32],raw=raw,raw_sha=sha(raw.encode()),event_key=key,group=g,split=a['split'],position=i,parent_source=a['source_id'],source_event=e,standalone_bpe=e['standalone_expected_bpe']))
 require(all(not refsets[a]&refsets[b]for a,b in itertools.combinations(SPLITS,2))and all(len(x)==4 and set(x.values())=={1}for x in law_counts.values())and len({r['source_id']for r in rows})==48 and len({tuple(r['bpe']['ids'])for r in rows})==48 and len({e['event_key']for e in events})==len({e['raw_sha']for e in events})==24,'independent refs, balanced literal law+context, exact distinct native source inventory');return groups,events

def main():
 p=argparse.ArgumentParser();p.add_argument('--vocab',required=True,type=Path);p.add_argument('--merges',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();b=OfflineBPE(a.vocab,a.merges);rows=[source(g,k,b)for g in range(12)for k in BITS];packet=dict(seed=SEED,scope='source-only repeated observed categorical transition, stable role/ref/mass/context and literal opposite order + paraphrase; no target or teacher',rows=rows);groups,events=inventory(packet);off=verify_offline_inventory(rows,b);packet.update(groups=groups,event_sources=events,offline=off);a.out.write_text(canonical(packet)+'\n');print('exact source views',len(rows),'groups',len(groups),'event clauses',len(events),'tokenizer pin',b.pins,'inventory',off['inventory_sha'])
if __name__=='__main__':main()
