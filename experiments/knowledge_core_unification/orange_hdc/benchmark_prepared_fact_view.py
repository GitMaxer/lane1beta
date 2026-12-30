import json,sys,time,random,statistics
from pathlib import Path
import panel as rp
import proposal as p
from pilot_scope import Registry,LiteralOccurrence
from prepared_fact_view import OccurrenceWindow,FactEvidenceWindow
def literal(sid,revision,raw,span,cls):return LiteralOccurrence(rp.SCOPE,sid,revision,f'{sid}:{revision}:{span.role}:{span.start}',raw,span.start,span.end,span.role,cls,span.literal)
def actual():
    qreg=Registry();freg=Registry();facts=p.FactSlotRegistry(freg);queries=[]
    for q in rp.source_panel():
        a=literal(q.source_id,q.revision,q.raw,q.cue,'person');b=literal(q.source_id,q.revision,q.raw,q.context,'place');qreg.add(a);qreg.add(b);queries.append((a,b,q.operation))
    for f in rp.observed_facts():
        rows=tuple(literal(f.source_id,0,f.raw,s,c)for s,c in zip((f.giver,f.receiver,f.context),('person','person','place')))
        for x in rows:freg.add(x)
        facts.observe(p.FactObservation(f.source_id,f.group,*rows))
    return qreg,facts,queries
def make_fact(freg,facts,i,slot,giver,receiver,context,status,group,revision=0):
    raw=f'{giver} sent {receiver} at {context} [witness {i}-{revision}]'.encode();s=f'f-{i}'
    def r(role,text,cls):
        at=raw.index(text.encode());return LiteralOccurrence(rp.SCOPE,s,revision,f'{s}-{revision}-{role}',raw,at,at+len(text),role,cls,text)
    rows=(r('giver',giver,'person'),r('receiver',receiver,'person'),r('context',context,'place'))
    for z in rows:freg.add(z)
    facts.observe(p.FactObservation(f'annotation-{i}-{revision}',group,*rows,status))
    return rows
def synthetic(n,seed):
    qreg=Registry();freg=Registry();facts=p.FactSlotRegistry(freg,cap=max(n+16,64));queries=[]
    for i in range(n):
        slot=i//4;giver=f'g{slot:05}';receiver=f'r{slot:05}' if not(slot%5==0 and i%4==3)else f'alt{slot:05}';context=f'c{slot%13:02}'
        status='negative' if slot%11==0 and i%4==2 else 'unknown'if slot%17==0 and i%4==1 else 'positive';group='one'if slot%7==0 else f'group-{i%4}'
        make_fact(freg,facts,i,slot,giver,receiver,context,status,group)
    r=random.Random(seed);slots=list(range(n//4));r.shuffle(slots);slots=slots[:10]+[n//4,n//4+1]
    for i,slot in enumerate(slots):
        role='receiver'if i%3==0 else 'giver';name=f'r{slot:05}'if role=='receiver'else f'g{slot:05}';context=f'c{slot%13:02}';raw=f'{name} in {context}?'.encode();sid=f'q-{i}'
        a=LiteralOccurrence(rp.SCOPE,sid,0,sid+'-0',raw,0,len(name),role,'person',name);at=raw.index(context.encode());b=LiteralOccurrence(rp.SCOPE,sid,0,sid+'-1',raw,at,at+len(context),'context','place',context);qreg.add(a);qreg.add(b);queries.append((a,b,'partner'))
    return qreg,facts,queries
def compare(qreg,facts,queries,kind,seed):
    t=time.perf_counter();w=FactEvidenceWindow.build(facts,qreg);build=time.perf_counter()-t
    count=0;native=0.;fast=0.;statuses={};repeats=3 if kind=='actual_shared_panel'else 1
    for _ in range(repeats):
     for a,b,op in queries:
        t=time.perf_counter();ref=facts._qualify(qreg,a,b,op);native+=time.perf_counter()-t
        t=time.perf_counter();got=w.qualify(a,b,op);fast+=time.perf_counter()-t
        assert got==ref;count+=1;statuses[got[0]]=statuses.get(got[0],0)+1
    current_rows=list(facts.sources._occ.values());random.Random(seed).shuffle(current_rows);current_rows=current_rows[:min(64,len(current_rows))]
    t=time.perf_counter();fresh=[facts.sources.current(z)for z in current_rows];stock_current=time.perf_counter()-t
    t=time.perf_counter();index=[w.source.current(z)for z in current_rows];view_current=time.perf_counter()-t;assert fresh==index
    facts.close()
    return dict(kind=kind,seed=seed,facts=len(facts._obs),fact_occurrences=len(facts.sources._occ),actual_queries=count,exact=count,states=statuses,build_s=build,native_s=native,view_s=fast,current_rows=len(current_rows),stock_current_s=stock_current,view_current_s=view_current)
if __name__=='__main__':
    dest=Path(sys.argv[1]);out=dict(status='in_progress',rows=[])
    def save():dest.write_text(json.dumps(out,indent=2)+'\n')
    out['rows'].append(compare(*actual(),'actual_shared_panel',15801));save()
    for seed in(15801,15803):
        for n in(64,256,512):
            out['rows'].append(compare(*synthetic(n,seed),'synthetic',seed));save()
    out['status']='complete';save()
