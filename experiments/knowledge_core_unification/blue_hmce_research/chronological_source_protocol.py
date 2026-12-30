#!/usr/bin/env python3
"""R10 literal two-event chronology source-only panel, no native owner."""
from source_protocol_common import *
import argparse,re
from collections import Counter,defaultdict

# Fresh literal refs R44-R55, four observed event labels, every label individually
# occurs in FIT. Each unordered label pair appears in exactly one source split.
NAMES=(('Robert','Linda'),('Susan','George'),('Emily','Harry'),('Nora','Alice'),('Diana','Felix'),('Clara','Oscar'))
LABELS=('copper','bronze','marble','velvet')
PAIRS=((0,1),(2,3),(0,2),(1,3),(0,3),(1,2))
CONTEXTS=('Dawn','Night')
SPLIT=('fit','fit','cal','cal','heldout','heldout')
def _entity(p):
    p=p.encode()
    return rb'(?P<%s_name>[A-Z][a-z]{1,15}) ref (?P<%s_ref>R[0-9]{2}) mass (?P<%s_mass>[0-9]{1,2}) tags (?P<%s_kind>[a-z]{2,16}) (?P<%s_texture>[a-z]{2,16})'%((p,)*5)
S,R=_entity('s'),_entity('r')
PATT=(re.compile(rb'(?P<context>Dawn|Night) file: '+S+rb' (?P<s_role>sent) the (?P<label>[a-z]{3,16}) parcel (?P<r_role>to) '+R),re.compile(rb'(?P<context>Dawn|Night) file: '+R+rb' (?P<r_role>received) the (?P<label>[a-z]{3,16}) parcel (?P<s_role>from) '+S))
QUERY=re.compile(rb'Report the (?P<marker>first|last) event label in this chronological log\.')
def parse(raw):
    require(type(raw)is bytes and 0<len(raw)<4096,'bounded exact source')
    chunks=raw.split(b'; ');require(len(chunks)==3 and b';'not in chunks[0]and b';'not in chunks[1],'exact two event clauses plus query')
    cursor=0;events=[]
    for n,chunk in enumerate(chunks[:2]):
        matches=[(i,p.fullmatch(chunk))for i,p in enumerate(PATT)];matches=[(t,m)for t,m in matches if m is not None];require(len(matches)==1,'full event clause grammar')
        template,m=matches[0]
        def sp(k):a,b=m.span(k);return dict(start=cursor+a,end=cursor+b,literal=m.group(k).decode())
        parts={}
        for pr,role in [('s','sender'),('r','recipient')]:
            fields={k:sp(pr+'_'+k)for k in ('name','ref','mass','kind','texture','role')}
            require(0<=int(fields['mass']['literal'])<=20,'bounded measured property')
            parts[role]=fields
        require(parts['sender']['ref']['literal']!=parts['recipient']['ref']['literal'],'distinct role refs')
        event=dict(position=n,span=dict(start=cursor,end=cursor+len(chunk),literal=chunk.decode()),template=template,context=sp('context'),label=sp('label'),participants=parts)
        events.append(event);cursor+=len(chunk)+2
    m=QUERY.fullmatch(chunks[-1]);require(m is not None,'exact chronological query grammar');a,b=m.span('marker');q=dict(span=dict(start=cursor,end=len(raw),literal=chunks[-1].decode()),marker=dict(start=cursor+a,end=cursor+b,literal=m.group('marker').decode()))
    def participant_key(e):
        return tuple(tuple(e['participants'][r][k]['literal']for k in ('name','ref','mass','kind','texture'))for r in ('sender','recipient'))
    require(participant_key(events[0])==participant_key(events[1])and events[0]['context']['literal']==events[1]['context']['literal'],'same literal roles/refs/properties/context across two events')
    require(events[0]['label']['literal']!=events[1]['label']['literal']and all(e['label']['literal']in LABELS for e in events),'distinct explicit observed events')
    return dict(events=events,query=q)
def semantic_event(e):
    return dict(context=e['context']['literal'],action='parcel_transfer',label=e['label']['literal'],participants={r:{k:v['literal']for k,v in part.items()if k!='role'}for r,part in e['participants'].items()})
def clauses(group,template):
    names=NAMES[group];refs=[f'R{44+2*group:02d}',f'R{45+2*group:02d}'];ctx=CONTEXTS[group%2]
    objs=[f'{names[i]} ref {refs[i]} mass {3+2*group+4*i} tags {("metal","cloth")[i]} {("smooth","rough")[i]}'for i in (0,1)]
    def render(label):
        return f'{ctx} file: {objs[0]} sent the {label} parcel to {objs[1]}' if template==0 else f'{ctx} file: {objs[1]} received the {label} parcel from {objs[0]}'
    return tuple(render(LABELS[k])for k in PAIRS[group])
def source(group,bits,bpe):
    order,template,query=bits;cl=clauses(group,template);cl=cl if order==0 else cl[::-1]
    raw=('; '.join((*cl,f'Report the {("first","last")[query]} event label in this chronological log.'))).encode()
    frame=parse(raw);enc=bpe.encode(raw)
    def witness(x):return bpe.span(raw,enc,x['start'],x['end'])
    def full_event(e):
        ef=dict(position=e['position'],span=witness(e['span']),template=e['template'],context=witness(e['context']),label=witness(e['label']),participants={})
        for r,fields in e['participants'].items():
            ff={k:witness(v)for k,v in fields.items()};a=fields['ref']['start'];z=fields['ref']['end'];require(raw[a-5:a]==b' ref 'and raw[a:a+1]==b'R','exact event ref marker/prefix')
            ff['ref_marker']=bpe.span(raw,enc,a-4,a-1);ff['ref_prefix']=bpe.span(raw,enc,a,a+1);ff['ref_digits']=bpe.span(raw,enc,a+1,z);a=fields['mass']['start'];require(raw[a-6:a]==b' mass ','exact event mass marker');ff['mass_marker']=bpe.span(raw,enc,a-5,a-1);ff['mass_value']=ff['mass']
            ef['participants'][r]=ff
        # Event standalone native tokenizer clause receipt, distinct from full
        # source occurrence tokenization; actual owner must verify both.
        c=e['span']['literal'].encode();ef['standalone_expected_bpe']=bpe.encode(c)
        return ef
    events=[full_event(e)for e in frame['events']];q=dict(span=witness(frame['query']['span']),marker=witness(frame['query']['marker']),standalone_expected_bpe=bpe.encode(frame['query']['span']['literal'].encode()))
    ordered=[semantic_event(e)for e in frame['events']];unordered=sorted(ordered,key=canonical)
    return dict(source_id='chronology-'+sha(raw)[:32],group=group,split=SPLIT[group],bits=list(bits),raw=raw.decode(),raw_sha=sha(raw),bpe=enc,events=events,query=q,ordered_events=ordered,unordered_events=unordered,event_label_pair=sorted(e['label']for e in ordered),ref_set=sorted(p['ref']for p in ordered[0]['participants'].values()))
def certificate(rows):
    by=defaultdict(list)
    for r in rows:by[r['group']].append(r)
    pairs=[]
    for g,z in sorted(by.items()):
        require(len(z)==8 and len({tuple(r['bits'])for r in z})==8,'full factorial source group')
        for axis,idx in [('chronology',0),('template',1),('query',2)]:
            for a in z:
                if a['bits'][idx]!=0:continue
                bits=list(a['bits']);bits[idx]=1;b=next(r for r in z if r['bits']==bits)
                require(a['unordered_events']==b['unordered_events']and a['ref_set']==b['ref_set'],'same literal unordered event multiset')
                if axis=='chronology':
                    require(a['ordered_events']==b['ordered_events'][::-1] and [e['span']['literal']for e in a['events']]==[e['span']['literal']for e in b['events']][::-1] and a['query']['span']['literal']==b['query']['span']['literal'],'exact reversed event clause bytes, query unchanged')
                elif axis=='template':
                    require(a['ordered_events']==b['ordered_events']and a['query']['span']['literal']==b['query']['span']['literal']and all(x['template']!=y['template']for x,y in zip(a['events'],b['events'])),'same semantics chronology, independently changed template')
                else:
                    require(a['ordered_events']==b['ordered_events']and [e['span']['literal']for e in a['events']]==[e['span']['literal']for e in b['events']] and a['query']['marker']['literal']!=b['query']['marker']['literal'],'exact same event clauses, only query marker changes')
                pairs.append(dict(group=g,split=SPLIT[g],axis=axis,left=a['source_id'],right=b['source_id']))
    groups={s:{r['group']for r in rows if r['split']==s}for s in ('fit','cal','heldout')};refs={s:{x for r in rows if r['split']==s for x in r['ref_set']}for s in groups};eps={s:{tuple(r['event_label_pair'])for r in rows if r['split']==s}for s in groups}
    for a,b in (('fit','cal'),('fit','heldout'),('cal','heldout')):require(not groups[a]&groups[b]and not refs[a]&refs[b]and not eps[a]&eps[b],'source refs and unordered event pair groups disjoint')
    require({x for p in eps['fit']for x in p}==set(LABELS),'all event labels observed FIT, held pairs novel')
    require(len(rows)==48 and len({r['source_id']for r in rows})==48 and len({tuple(r['bpe']['ids'])for r in rows})==48,'48 exact distinct source/BPE rows')
    C=Counter((p['split'],p['axis'])for p in pairs);require(all(C[s,k]==8 for s in groups for k in ('chronology','template','query')),'8 exact disjoint pair sources per factor/split')
    return dict(groups={s:sorted(z)for s,z in groups.items()},refs={s:sorted(x)for s,x in refs.items()},event_pairs={s:sorted(x)for s,x in eps.items()},coverage={s:{k:C[s,k]for k in ('chronology','template','query')}for s in groups},pairs=pairs,group_counts={s:2 for s in groups})
def visible_teacher(rows,bpe):
    # Separate diagnostic, not imported by geometry. Literal first/last label
    # already appears in source; never call this while constructing routing.
    out=[]
    for r in rows:
        marker=r['query']['marker']['literal'];label=r['ordered_events'][0 if marker=='first'else 1]['label'];out.append(dict(source_id=r['source_id'],visible_label=label,expected_bpe=bpe.encode(label.encode())['ids']))
    return dict(scope='optional visible composition diagnostic only; explicit source label already present; never geometry input or hidden learning evidence',rows=out)
def main():
    import itertools
    p=argparse.ArgumentParser();p.add_argument('--vocab',required=True,type=Path);p.add_argument('--merges',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--visible-teacher-out',required=True,type=Path);a=p.parse_args();b=OfflineBPE(a.vocab,a.merges);rows=[source(g,k,b)for g in range(6)for k in itertools.product((0,1),repeat=3)];c=certificate(rows);a.out.write_text(canonical(dict(scope='prospective source-only chronological two-event source protocol; expected offline BPE, no owner or answer output in source rows',pins=b.pins,rows=rows,certificate=c))+'\n');a.visible_teacher_out.write_text(canonical(visible_teacher(rows,b))+'\n');print(len(rows),c['coverage'])
if __name__=='__main__':main()
