#!/usr/bin/env python3
"""Independent actual G12 source→precleanup→physical→CA3 writer audit.

No target in admission. Full actual pole bank reconstruction via production
framed digest. Each admitted source's pre-cleanup input and actual physical
preparation/writer receipts must join. Read-only free score/retention separate.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from audit_native_v3 import iter_receipts,req,score,unpack
from audit_phase_admission import digest_bank,unit
from g12_source_panel import parse,key
from source_panel import Source
from g12_precleanup_admission import ARMS,MERGE

def run(path):
    start=None;terminal=None;cases={};owners={};pending={};preps={};gate_writes={};joined=set();finished={};restored=set();panels=collections.defaultdict(dict);physics=collections.Counter();dose={};rows=0;parity=None
    for r in iter_receipts(path):
        rows+=1;st=r['stage'];g=(r.get('order'),r.get('arm'));wave=r.get('wave')
        if st=='start':
            start=r;req(tuple(r['arms'])==ARMS,'prospective actual five arms')
            for x in r['cases']:
                s=Source(x['key'],0,x['prompt'].encode(),x['split'],x['phase'],x['template']);req(s.digest==x['raw_sha']and parse(s.raw)is not None and repr(key(s))==x['route_key'],'exact source key/raw')
                req(not x['response_ids']or len(x['response_ids'])==1 and x['response_ids'][0]not in x['prompt_ids']and x['response'].encode()not in s.raw,'actual hidden target absent source')
                cases[x['key']]=x
            req(len(cases)==72,'frozen source cohort')
        elif st=='stock_clone_parity':parity=r;req(r['status']=='PASS'and r['cases']==2,'actual pristine native clone parity')
        elif st=='arm_start':
            req(g not in owners and r['owner']==start['owner']and r['W']==start['W']and r['clock']==0,'pristine same-owner arm')
            owners[g]=dict(bank=np.empty((0,64),np.float32),route_rows=[],writes=[],admissions=[],refusals=collections.Counter())
        elif st=='hmce_begin'and wave is not None and g in owners:
            x=cases[r['source']];req(r['train']and x['split']=='train'and r['raw_sha']==x['raw_sha']and r['prompt_ids']==x['prompt_ids'],'exact train source-only observation')
            pending[g]=dict(begin=r,admission=None,selected=None)
        elif st=='g12_admission_refusal'and wave is not None and g in owners:owners[g]['refusals'][r['reason']]+=1
        elif st=='g12_admission':
            req(g in owners and wave is not None and g[1]in('precleanup_only','hybrid','hybrid_route_sham'),'train-only qualified prospective admission arm')
            p=pending[g];b=p['begin'];o=owners[g];x=cases[r['source']];req(p['admission']is None and x['split']=='train'and r['raw_sha']==x['raw_sha']and r['source']==b['source']and r['prompt_ids']==x['prompt_ids']and all(t in r['prompt_ids']for t in r['retained_ids']),'real source BPE admission scope')
            q=unpack(r['actual_precleanup']);n=unpack(r['normalized_candidate']);req(np.max(np.abs(unit(q)-n))<2e-7,'actual normalized precleanup input')
            bank=o['bank'];i=r['actual_cleanup_row'];req(len(bank)==r['bank_rows']and len(bank)>0 and 0<=i<len(bank)and np.array_equal(unpack(r['actual_cleanup_pole']),bank[i])and r['actual_cleanup_resonance']>=.25,'actual positive old physical row before admission')
            sims=bank.astype(np.float64)@n;req(abs(float(sims.max())-r['all_bank_max'])<2e-6 and r['all_bank_max']<MERGE,'exact current native pole bank substantial novelty')
            matches=[j for j,ks in enumerate(o['route_rows'])if r['route_key']in ks];req(matches==r['eligible_rows'],'source-specific actual route eligibility')
            if matches:req(abs(float(sims[matches].max())-r['eligible_max'])<2e-6 and r['eligible_max']<MERGE,'no qualified prior source matching row')
            else:req(r['eligible_max']is None,'no existing route')
            p['admission']=r;o['admissions'].append(r)
        elif st=='g12_admission_selected':
            p=pending[g];req(p['admission']is not None and p['admission']['source']==r['source'] and p['admission']['normalized_candidate']['sha256']==r['vector']['sha256']and not any(i>=0 for i in r['flat_indices'])and r['flat_resonances']==[0.0],'actual new selected q, no fake retrieved row')
            p['admission_selected']=r
        elif st=='hmce_selected'and wave is not None and g in owners:
            p=pending[g];req(p['begin']['source']==r['source'],'same actual source completion');p['selected']=r
        elif st=='train_query'and g in owners:
            p=pending[g];k=(*g,wave,r['lesson']);req(k not in preps and p['selected']is not None and p['begin']['source']==r['key']and p['selected']['selected_query']['sha256']==r['q']['sha256'],'actual native train query source join')
            if p['admission']is not None:
                a=p['admission'];req(p.get('admission_selected')is not None and a['normalized_candidate']['sha256']==r['q']['sha256'],'actual selected precleanup admission q')
                cleanup=[x for x in r['events']if x['stage']=='ca3_cleanup'];realprep=[x for x in r['events']if x['stage']=='preparation'];phys=[x for x in r['events']if x['stage']=='physical']
                req(len(cleanup)==1 and cleanup[0]['q']['sha256']==a['actual_precleanup']['sha256']and cleanup[0]['pole']['sha256']==a['actual_cleanup_pole']['sha256']and cleanup[0]['top_index']==a['actual_cleanup_row'],'actual single native cleanup before new admission')
                req(len(realprep)==1 and realprep[0]['q']['sha256']==r['q']['sha256']and phys and phys[0]['input']['sha256']==r['q']['sha256'],'actual admitted cue entered real physical preparation')
            preps[k]=(p,r);pending.pop(g)
        elif st=='relation_write'and g in owners:
            li=len([k for k in gate_writes if k[:3]==(*g,wave)]);gate_writes[(*g,wave,li)]=r
        elif st=='ca3_write'and g in owners:
            k=(*g,wave,r['lesson']);p,t=preps.pop(k);w=gate_writes[k];o=owners[g];bank=o['bank'];i=r['selected'];n=r['n_before'];new=r['n_after']-n
            req(len(bank)==n and digest_bank(bank)==r['bank_before'],'exact actual reconstructed full bank before write')
            req(w['source']==r['key']==t['key']and w['query_sha']==r['q']['sha256']and w['row']==i and w['new']==bool(new),'actual source route/native writer row/vector join')
            q=unpack(r['q']);pole=unpack(r['pole_after']).astype(np.float32);req(new in(0,1)and 0<=i<r['n_after'],'bounded actual writer allocation')
            if p['admission']is not None:req(np.max(np.abs(q-unit(unpack(p['admission']['normalized_candidate']))))<2e-7,'actual admitted cue survives native memory writer normalization')
            if new:
                req(i==n and np.array_equal(pole,q.astype(np.float32)),'actual new row physically equals real writer query')
                bank=np.concatenate((bank,pole.reshape(1,64)),axis=0);o['bank']=bank;o['route_rows'].append({w['route_key']})
            else:
                req(i<n and np.array_equal(bank[i],pole),'existing native row vector unchanged below capacity');bank[i]=pole;o['route_rows'][i].add(w['route_key'])
            req(digest_bank(bank)==r['bank_after'],'exact actual reconstructed full bank after write')
            o['writes'].append(dict(wave=wave,lesson=r['lesson'],source=r['key'],row=i,new=bool(new),admitted=p['admission']is not None,writer_sha=r['q']['sha256']))
        elif st=='g12_admission_writer_join':
            k=(*g,wave,r['lesson']);req(k not in joined,'unique actual admission writer join');joined.add(k)
            row=next(x for x in owners[g]['writes']if (x['wave'],x['lesson'])==(wave,r['lesson']));req(row['admitted']and row['source']==r['source']and row['row']==r['actual_written_row']and row['writer_sha']==r['actual_writer_q_sha']and r['normalization_max_abs']<2e-7,'actual admitted physical writer receipt')
        elif st=='hmce_train_physical'and g in owners:physics[(*g,wave)]+=1
        elif st=='dose_summary'and g in owners:dose[(*g,wave)]=r
        elif st=='panel'and g in owners:
            x=cases[r['key']];req(r['expected']==(x['response_ids']+[50256]if x['response_ids']else None),'exact expected ordinary full vocabulary response')
            for z in r['ranks']:score(z)
            free=[z for z in r['events']if z['stage']=='physical'];req(len(free)==r['actual']['physical_ticks']and all(b['tick']==a['tick']+1 for a,b in zip(free,free[1:])),'actual free ticks')
            if r['exact']is True:req(r['actual']['decision_ids']==r['expected']and r['actual']['learned_eos']and r['actual']['eventless_decisions']==0,'actual native full answer+EOS')
            panels[(*g,r['tag'])][r['key']]=r
        elif st=='arm_terminal'and g in owners:finished[g]=r
        elif st=='arm_restored'and g in owners:req(r['owner']==start['owner']and r['W']==start['W']and r['clock']==0,'exact restored arm');restored.add(g)
        elif st=='terminal':terminal=r
    req(start is not None and parity is not None and terminal is not None and terminal['status']in ('COMPLETE','MECHANICAL_COMPLETE'),'complete actual G12 run')
    out={}
    for g,o in owners.items():
        req(g in finished and g in restored,'complete restored arm');t=finished[g];writes=o['writes'];adm=[x for x in writes if x['admitted']];req(len(adm)==len(o['admissions'])==sum(k[:2]==g for k in joined),'every admitted cue actual native writer joined')
        lesson_expected=4 if start['mechanical'] else 32;waves=1 if start['mechanical']else start['waves'];req(len(writes)==2*waves*lesson_expected,'balanced actual lesson count')
        for wave in range(1,2*waves+1):req(physics[(*g,wave)]==dose[(*g,wave)]['physical_ticks']==10*lesson_expected,'actual full training physical ticks')
        first=panels[(*g,'post-first')];after=panels[(*g,'retention-first')];second=panels[(*g,'post-second')];req(set(first)==set(after),'paired actual prior source retention');old=[k for k,v in first.items()if v['exact']is True]
        req(t['old_answers']['prior_exact']==len(old)and t['old_answers']['retained']==sum(after[k]['exact']is True for k in old),'actual specific prior answer retention');strict=not start['mechanical']and sum(v['expected']is not None for v in first.values())==32 and all(v['exact']is True for v in first.values()if v['expected']is not None);req(strict==t['strict_first_acquired'],'strict acquisition gate distinct')
        def stat(p):return {c:dict(n=sum(z['category']==c for z in p.values()),exact=sum(z['category']==c and z['exact']is True for z in p.values()))for c in sorted({z['category']for z in p.values()})}
        out['/'.join(g)]=dict(lessons=len(writes),actual_train_ticks=sum(physics[(*g,w)]for w in range(1,2*waves+1)),admissions=len(adm),admission_new_rows=sum(x['new']for x in adm),rows=len(o['bank']),refusals=dict(o['refusals']),post_first=stat(first),retention=stat(after),post_second=stat(second),prior_exact=len(old),retained=sum(after[k]['exact']is True for k in old),prior_lost_eventless=sum(not after[k]['ranks'][0]['eventful']for k in old if after[k]['exact']is not True),strict=strict,actual_writes=writes)
    req(len(out)==len(start['orders'])*len(ARMS),'all prospectively declared arms complete')
    return dict(scope='actual native training, full bank before/after digest, qualified source cue physically selected and actual native writer; no external output authority',rows=rows,seed=start['seed'],status=terminal['status'],arms=out)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:{x:y for x,y in v.items()if x!='actual_writes'}for k,v in d['arms'].items()})
if __name__=='__main__':main()
