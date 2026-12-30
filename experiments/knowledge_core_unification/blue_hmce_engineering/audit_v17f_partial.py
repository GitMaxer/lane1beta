#!/usr/bin/env python3
"""Lossless truncated gzip salvage of observed complete JSONL lines only.
No synthetic terminal or final retention/B acquisition claim."""
import argparse,collections,hashlib,json,zlib,base64
from pathlib import Path
import numpy as np
from audit_v17f_actual import history,witness,need,sha
def audit(paths,prior):
    d=zlib.decompressobj(16+zlib.MAX_WBITS);gh=hashlib.sha256();rh=hashlib.sha256();lc=hashlib.sha256();pending=b'';size=0;raw_size=0;lines=0;last=None;stage=collections.Counter();caps=collections.defaultdict(list);waves={};panels=collections.defaultdict(list);checks={};hist={};writer=collections.Counter();scores=0
    def consume(z):
        nonlocal scores,last
        last=z;st=z['stage'];stage[st]+=1
        if st in ('v17d_A_passive_cap_chunk','v17f_B_passive_cap_chunk'):
            caps[z['wave']].extend(e['tick']for e in z['events']if e['stage']=='physical')
        elif st=='v17_native_source_writer':writer[int(z['lesson'].split('-')[0][4:])]+=1
        elif st in ('v17d_A_wave_terminal','v17f_B_wave_terminal'):
            w=z['wave'];t=z['training'];need(caps[w]==list(range(t['start_tick']+1,t['end_tick']+1))and t['physical_ticks']==320 and t['expected_positions']==64 and t['scored']+t['eventless']==64 and z['source_native_writes']==32,'actual complete observed native training wave')
            waves[w]=dict(actual_ticks=t['physical_ticks'],scored=t['scored'],eventless=t['eventless'],actual_source_writers=z['source_native_writes'])
        elif st=='v17_actual_free':
            tag=z['tag'];k=z['source_instance_sha'];p=z['actual'];ids=[];first=None;eventful=True
            for r in z['ranks']:
                if not r['eventful']:eventful=False;continue
                b=base64.b64decode(r['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');need(a.size==50257 and np.isfinite(a).all()and sha(b)==r['score_f32_sha256'] and int(a.argmax())==r['winner'],'actual independent full-vocab native score and argmax');scores+=1;ids.append(r['winner'])
                if r['position']==0:first=r['winner']
            if eventful:need(ids==p['decision_ids'],'actual native decisions match full scores')
            q=[x for x in z['source_receipts']if x['stage']=='v17_source_selected'];need(len(q)==1 and not q[0]['foreign_fallback']and not z['teacher_forced']and not z['target_output_authority'],'actual literal no teacher/foreign authority')
            if tag in ('A96','A192'):
                a=witness(z);b=prior[(tag,k)];checks[(tag,k)]=[f for f in a if a[f]!=b[f]]
            panels[tag].append(dict(source=k,source_id=z['source_id'],category=z['category'],expected=z['expected'],decisions=p['decision_ids'],exact=z['exact'],eventful_first=first is not None,first_correct=first==z['expected'][0],natural_eos=p['learned_eos'],eventless_decisions=p['eventless_decisions'],immediate_eos=p['immediate_eos'],owner=z['owner']['raw_owner'],W=z['owner']['W'],tick=z['owner']['tick'],physical_ticks=p['physical_ticks']))
        elif st=='v17f_exact_historical_A_checkpoint':hist[z['tag']]=z
    def feed(b):
        nonlocal pending,raw_size,lines
        if not b:return
        rh.update(b);raw_size+=len(b);pending+=b;ss=pending.split(b'\n');pending=ss.pop()
        for l in ss:
            z=json.loads(l);lc.update(l+b'\n');lines+=1;consume(z)
    for path in paths:
        with path.open('rb')as f:
            for chunk in iter(lambda:f.read(1<<20),b''):
                gh.update(chunk);size+=len(chunk);feed(d.decompress(chunk))
    feed(d.flush())
    need(not d.eof and last is not None and not stage['terminal'],'truncated actual gzip no synthetic terminal')
    for t,p in panels.items():need(len({r['source']for r in p})==len(p)and len({(r['owner'],r['W'],r['tick'])for r in p})==1,'actual one free owner per observed panel')
    for t,z in hist.items():need(z['all_exact']and len([v for (k,_),v in checks.items()if k==t])==24 and all(not v for (k,_),v in checks.items()if k==t),'independently verified actual historical A96/A192 full parity')
    need(set(waves)==set(range(1,10))and all(writer[w]==32 for w in waves),'all fixed A192/B96 native training complete')
    sums={k:dict(observed=len(v),exact=sum(r['exact']for r in v),eventful_first=sum(r['eventful_first']for r in v),first_correct=sum(r['first_correct']for r in v),natural_eos=sum(r['natural_eos']for r in v),immediate_eos=sum(r['immediate_eos']for r in v),eventless_second=sum(r['eventless_decisions']>0 and r['eventful_first']for r in v),physical_ticks=sum(r['physical_ticks']for r in v),rows=v)for k,v in panels.items()}
    return dict(status='TRUNCATED_EXECUTOR_TRANSPORT_NO_TERMINAL',compressed_sha=gh.hexdigest(),compressed_bytes=size,gzip_eof=d.eof,recovered_raw_sha=rh.hexdigest(),recovered_raw_bytes=raw_size,complete_lines_sha=lc.hexdigest(),complete_lines=lines,incomplete_tail_bytes=len(pending),incomplete_tail_sha=sha(pending),last_complete_stage=last['stage'],last_complete=last,stages=dict(stage),verified_score_arrays=scores,waves=waves,panels=sums,historical_A={t:dict(n=sum(k==t for k,_ in checks),exact=sum(not v for (k,_),v in checks.items()if k==t))for t in hist},terminal_present=False,owner_restore_proven=False,complete_A_retention_claim=False,complete_B_acquisition_claim=False,scope='Observed complete JSONL lines only; exact partial bytes preserved, no terminal invented.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('parts',nargs='+',type=Path);p.add_argument('--history',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=audit(a.parts,history(a.history));a.out.write_text(json.dumps(z,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v if k!='panels' else {g:{a:b for a,b in q.items()if a!='rows'}for g,q in v.items()}for k,v in z.items()if k!='last_complete'},sort_keys=True))
