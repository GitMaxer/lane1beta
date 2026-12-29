import argparse,importlib.util,json,subprocess
from pathlib import Path
import torch
from probe import PIN,ASSETS,digest,core,case,thash
from ziwago.organism.trainer_handoff import runtime_source_sha256
PREFIX='archive identifier reference record project object catalog label report entry '
KNOWN=('AB','AC','да','не','кот','кит','α','β','猫','狗','猫','犬','고양이','강아지','نعم','لا','כן','לא','हाँ','नहीं','হ্যাঁ','না','ใช่','ไม่','có','không','-7','+7','0.1','0.2','🟢','🔴')
# Chinese/Japanese use same glyph 猫; duplicate byte source is intentionally
# not counted twice as a distinct owner. Replace second occurrence with a
# separate short Japanese ideograph before any physical scale run.
KNOWN=tuple('鳥' if i==10 else v for i,v in enumerate(KNOWN))
UNKNOWN=('AD','кедр','γ','魚','네','-8','0.3','🟡')
def load_span(path):
    spec=importlib.util.spec_from_file_location('overnight_span_ref',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def source_codes(c,text,span):
    ids=tuple(c.encode_text(text));q=c.compute_stimulus_vec64(list(ids));s=span.span_view(c,ids)[0]
    h=c.life.hippo.episodic
    def code(v):
        x=torch.nn.functional.pad(v.unsqueeze(0),(0,max(0,h.cfg.n_ec-v.numel())))[:,:h.cfg.n_ec]
        return h.vsa_dht.vector_to_block_code(h.encode_ec(h._prepare_waking_ec(x)),0)
    return ids,thash(q),code(q),code(s)
def recall(dht,codes):
    r=dht.retrieve_multiprobe([tuple(x) for x in codes],ca1_mismatch=.35,top_k=5)
    return dict(ids=r['top_episode_ids'],scores=r['top_scores'],probes=r['n_probes_used'],inspected=r['inspected_records'])
@torch.no_grad()
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
    assert len(set(KNOWN))==32
    span=load_span(a.span_module)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];owners=[];ticks=0
    for seed in (71,72):
        coord=core(a,seed);banks={k:core(a,seed).life.hippo.episodic.vsa_dht for k in ('stock','raw_anchor','span_anchor')}
        captures=[];owner={}
        for i,label in enumerate(KNOWN):
            text=PREFIX+label;ids,qsha,raw,sp=source_codes(coord,text,span)
            r=case(a,seed,i,'central',text);assert r['source_sha']==qsha
            ticks+=len(r['ticks']);captures.append((r,ids,raw,sp))
            dyn=r['ticks'][0]['codes']
            keys={'stock':dyn,'raw_anchor':[raw,*dyn[1:]],'span_anchor':[sp,*dyn[1:]]}
            ep=[banks[k].store_composite_episode(v,salience=.5,ca1_mismatch=.1) for k,v in keys.items()]
            assert len(set(ep))==1
            owner[ep[0]]=dict(ids=ids,raw_anchor=raw,span_anchor=sp,source=i)
        owners.append(dict(seed=seed,owners=owner))
        def evaluate(r,ids,raw,sp,known):
            target=next((k for k,v in owner.items() if v['source']==r['source']),None) if known else None
            for t in r['ticks']:
                dyn=t['codes'];keys={'stock':dyn,'raw_anchor':[raw,*dyn[1:]],'span_anchor':[sp,*dyn[1:]]};d={}
                for k,v in keys.items():
                    w=recall(banks[k],v);top=w['ids'][0] if w['ids'] else None
                    if k!='stock':
                        code=raw if k=='raw_anchor' else sp
                        hits=[j for j,o in owner.items() if o[k]==code]
                        w['matching_anchor_ids']=hits;w['code_gate']=top is not None and hits==[top]
                        w['source_gate']=bool(w['code_gate'] and owner[top]['ids']==ids)
                    d[k]=w
                rows.append(dict(seed=seed,source=r['source'],known=known,arm=r['arm'],tick=t['tick'],target=target,ids=ids,raw_code=raw,span_code=sp,**d))
        for r,ids,raw,sp in captures:
            evaluate(r,ids,raw,sp,True)
            text=PREFIX+KNOWN[r['source']];low=case(a,seed,r['source'],'vigilance_low',text)
            assert low['source_sha']==r['source_sha'];ticks+=len(low['ticks'])
            evaluate(low,ids,raw,sp,True)
        for i,label in enumerate(UNKNOWN):
            text=PREFIX+label;ids,qsha,raw,sp=source_codes(coord,text,span)
            for arm in ('central','vigilance_low'):
                r=case(a,seed,100+i,arm,text);assert r['source_sha']==qsha;ticks+=len(r['ticks']);evaluate(r,ids,raw,sp,False)
        print(seed,'done',ticks,flush=True)
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),physical_ticks=ticks,sll_updates=0,known=KNOWN,unknown=UNKNOWN,span_module_sha=digest(a.span_module.read_bytes()),owners=owners,rows=rows),f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(rows),ticks)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--span-module',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
