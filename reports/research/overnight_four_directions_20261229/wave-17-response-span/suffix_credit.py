"""Actual bounded Wave16 credit protection for shared-suffix lexical paths."""
import argparse,json
from pathlib import Path
import torch
import sequence
from actual import probe
from control import setup
from layout import raw
from probe import clock,sha,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256

def run(a,seed,arm):
    prior=json.loads((a.dir/f'qualified_{seed}_raw_shared_suffix.json').read_text())['result'];cases=prior['cases'];prompts=['emit ordered literal '+s['word'] for s in cases]
    o,c=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id
    bycan={x['canonical'][0]:x for x in cases};native=sequence.TokenizedDialogPair
    def pair(tag,source,response,*args,**kw):
        x=bycan[response[0]];assert raw(v,x['alternative']).hex()==x['bytes_hex'] and len(x['alternative'])==2
        return native(tag,source,list(x['alternative']),*args,**kw)
    records=[];updates=[];owners=[];bank={};sequence.TokenizedDialogPair=pair
    try:
        for w in range(1,13):
            for i in ((0,1) if w%2 else (1,0)):
                x=cases[i];r=sequence.train_pair(o,c,h,l,prompts[i],x['word'],'wave15-control-'+str(i),arm,w,i,updates,bank);records.append(r)
                if r['owner'] is not None:owners.append(r['owner'])
            if w in (1,4,8,12):print('suffix credit',seed,arm,w,clock(c),flush=True)
    finally:sequence.TokenizedDialogPair=native
    free=[];teacher=[]
    for i,x in enumerate(cases):
        for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):
            y=probe(o,c,prompts[i],x['alternative']+[es],hist,False,max_tokens=5);free.append(y)
            z=probe(o,c,prompts[i],x['alternative']+[es],hist,True);teacher.append(z)
            print('suffix free',seed,arm,i,hist,y['decisions'],y['complete'],flush=True)
    return dict(seed=seed,arm=arm,cases=cases,training=records,updates=updates,owners=owners,free=free,teacher=teacher,training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for x in free+teacher),sll=int(l.total_updates),verified_owners=len(owners),public_calls=len(free),teacher_calls=len(teacher))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',choices=['span_trust','bank_span'],required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,a.seed,a.arm);(a.dir/f'suffix_credit_{a.seed}_{a.arm}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
