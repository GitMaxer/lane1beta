"""Actual matched no-plasticity cue interventions and qualified retention controls."""
import argparse,json
from pathlib import Path
import torch
from actual import train,variants,probe,compare,FIXTURE
from control import setup
from sequence import run as sequence_run,free_sequence,FIXTURE as SEQ,HIST
from span_cue import variant
from probe import clock,sha,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256
ARMS=('native','canonical_last','ordered_byte')

def capture(o,c,source,targets,history,teacher,arm):
    old=c._language_token_components;records=[];c._language_token_components=variant(old,arm,records)
    try:r=probe(o,c,source,targets,history,teacher)
    finally:c._language_token_components=old
    rr=[x for x in r['rows'] if x['prefix']];assert len(records)==len(rr) and all(x['prefix']==y['prefix'] for x,y in zip(records,rr))
    r['references']=records;r['arm']=arm
    return r

def evaluate(a,seed):
    o,c=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;es=c.eos_token_id
    rows=[train(o,c,'emit neutral anchor',c.encode_text('ready'),'bootstrap',1)];spec=[dict(source=s,**variants(c,t,cut)) for s,t,cut in FIXTURE[seed]]
    for w in range(2,6):
        for k in ((0,1,2) if w%2==0 else (2,1,0)):
            x=spec[k];rows.append(train(o,c,x['source'],x['ref'],'wave17-'+str(k),w))
    checkpoint=dict(tick=clock(c),projector=sha(l.w_projector));queries=[];comp=[]
    for k,s in enumerate(spec):
        for hist in ((),('outside weather',)):
            stock_a=probe(o,c,s['source'],s['ref']+[es],hist,True);stock_b=probe(o,c,s['source'],s['alt']+[es],hist,True)
            queries.extend([dict(stock_a,arm='stock',i=k),dict(stock_b,arm='stock',i=k)])
            for arm in ARMS:
                x=capture(o,c,s['source'],s['ref']+[es],hist,True,arm);y=capture(o,c,s['source'],s['alt']+[es],hist,True,arm)
                if arm=='native':
                    for p,q in ((stock_a,x),(stock_b,y)):assert p['rows']==q['rows'] and p['ticks']==q['ticks']
                cc=compare(c,x,y,s['cut']);aa={u['bytes_hex']:u for u in x['references']};bb={u['bytes_hex']:u for u in y['references']}
                refs=[dict(bytes_hex=z,a=aa[z]['reference_sha'],b=bb[z]['reference_sha'],same=aa[z]['reference_sha']==bb[z]['reference_sha']) for z in sorted(aa.keys()&bb.keys())]
                if arm!='native':assert all(z['same'] for z in refs)
                comp.append(dict(i=k,history=list(hist),arm=arm,references=refs,**cc));queries.extend([dict(x,i=k),dict(y,i=k)])
                z=capture(o,c,s['source'],s['ref']+[es],hist,False,arm);queries.append(dict(z,i=k))
            print('cue',seed,k,hist,[(q['arm'],q['decisions']) for q in queries[-9:] if not q['teacher']],flush=True)
    return dict(seed=seed,checkpoint=checkpoint,spec=spec,training=rows,queries=queries,comparisons=comp,training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for x in queries),sll=int(l.total_updates),verified_owners=sum(x['accepted'] for x in rows),public_calls=sum(not x['teacher'] for x in queries),teacher_calls=sum(x['teacher'] for x in queries))

def retention(a,seed):
    a.waves=12 if seed==182 else 4;a.prefix_role=seed==184;arm='bank_span' if seed==182 else 'span_trust';o,c,base=sequence_run(a,seed,arm,return_core=True);l=c.spiking_language_loop
    assert base['accepted'], 'qualified controls required'
    old=c._language_token_components;rows=[]
    for i,(prompt,target) in enumerate(SEQ[seed]):
        for hist in HIST:
            stock=free_sequence(o,c,prompt,target,hist);rows.append(dict(stock,arm='stock',i=i));assert stock['correct']
            for kind in ARMS:
                if seed==184 and kind=='native':continue # old is already the wave16 ordered-token variant, not inspectable source
                r=[]
                # For seed184 replace its prior explicit previous-lane wrapper with a new variant of the actual native class method only.
                import types
                native=types.MethodType(type(c)._language_token_components,c)
                c._language_token_components=variant(native,kind,r)
                try:q=free_sequence(o,c,prompt,target,hist)
                finally:c._language_token_components=old
                if seed==182 and kind=='native':assert q==stock
                rows.append(dict(q,arm=kind,i=i,references=r))
            print('retention',seed,i,hist,[(q['arm'],q['decision']) for q in rows[-4:]],flush=True)
    return dict(seed=seed,base=base,queries=rows,training_ticks=base['training_ticks'],physical_ticks=base['physical_ticks']+sum(x['ticks'] for x in rows),sll=base['sll'],verified_owners=base['verified_owners'],public_calls=base['public_calls']+len(rows),teacher_calls=base['teacher_calls'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--retention',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=retention(a,a.seed) if a.retention else evaluate(a,a.seed);(a.dir/f'{"retention" if a.retention else "cue"}_{a.seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
