"""Recompute scientific qualification from the full registered native receipts.

Raw receipts are execution evidence from CI, not a proof of chronology by
themselves. Unmatched pretraining/initial state blocks paired attribution.
"""
import argparse,json
from collections import Counter
from pathlib import Path
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore

SEEDS={4547:0,4561:1}
ARMS=("stock","flat","B","C","CB")
EOS=50256

def req(v,m):
    if not v:raise ValueError(m)

def is_exact(r):return r['ids']==r['expected'] and r['finish']=='learned_eos'

def pairs(rows):
    by={}
    for r in rows:
        by.setdefault((r['expected'][0],r['key'].rsplit('.',1)[-1]),[]).append(r)
    result=[]
    for group in by.values():
        req(len(group)==2,'pair inventory')
        a,b=group
        req(a['expected'][1:]!=b['expected'][1:] and a['prompt']!=b['prompt'],'different continuation and source')
        x,y=a['port_windows'],b['port_windows']
        ax,bx=(x[1] if len(x)>1 else None),(y[1] if len(y)>1 else None)
        reached=bool(ax and bx)
        vals=dict(keys=[a['key'],b['key']],correct_first=all(r['ids'] and r['ids'][0]==r['expected'][0] for r in group),
            both_exact=is_exact(a) and is_exact(b),
            different_target_content=a['expected'][1]!=EOS and b['expected'][1]!=EOS and a['expected'][1]!=b['expected'][1],
            different_hkb=a['hkb_source']!=b['hkb_source'],reached_second=reached,
            different_ca3=bool(reached and ax['ca3']!=bx['ca3']),
            different_spikes=bool(reached and [f['spikes'] for f in ax['frames']]!=[f['spikes'] for f in bx['frames']]),
            different_mesh=bool(reached and [f['mesh'] for f in ax['frames']]!=[f['mesh'] for f in bx['frames']]))
        result.append(vals)
    return dict(n=len(result),both_exact=sum(p['both_exact'] for p in result),correct_first=sum(p['correct_first'] for p in result),
                both_non_eos_distinct=sum(p['different_target_content'] for p in result),
                both_non_eos_distinct_exact=sum(p['different_target_content'] and p['both_exact'] for p in result),rows=result)

def verify_window(w,mode):
    ticks={f['tick'] for f in w['frames']}
    req(len(ticks)==len(w['frames'])==w['ticks'],'window ticks')
    req(len(w['active'])<=2 and len(w['active'])==len(w['weights']),'HKB top-k')
    req(w['operator_calls'] in (0,3),'actual operator count')
    seen=set()
    for r in w['deliveries']:
        pair=(r['tick'],r['zone'])
        req(pair not in seen and r['zone'] in w['active'],'duplicate/foreign branch')
        seen.add(pair)
        req(r['dose']>=0 and r['dose']<=.10001*r['base_norm'] and r['energy']>=0 and r['energy']<=1,'dose bound')
        if mode in ('observe','stock'):req(r['base']==r['afferent'] and r['dose']==0,'stock parity')
        if mode in ('flat','B'):req(r['kind']=='collapsed','flat control')
        if mode in ('C','CB'):req(r['kind']!='collapsed','separate role port')
    return len(w['deliveries']),sum(r['dose']>0 for r in w['deliveries'])

def verify(r):
    req(r['schema']=='native_knowledge_consolidation.v1' and r['origin']=='actual_cpu_flat' and not r['production_enabled'],'scope')
    seed=r['seed'];arm=r['arm'];req(seed in SEEDS and arm in ARMS and r['shape']==[4,256] and r['vocabulary']==50257,'registered source')
    before=NativeKnowledgeCore.from_state(r['hkb_before']);after=NativeKnowledgeCore.from_state(r['hkb_after'])
    protected={p.key:p.fingerprint for p in before.pages if p.protected}
    req(all(next((p.fingerprint for p in after.pages if p.key==k),None)==v for k,v in protected.items()) and r['protected_page_exact'],'retention of protected geometry')
    req(r['pretrained_ticks']==sum(w['ticks'] for w in r['pretrain']),'training ticks')
    req(r['extra_training_ticks']==sum(w['ticks'] for w in r['extra']),'extra ticks')
    req([w['wave'] for w in r['pretrain']]==list(range(1,13)) and [w['wave'] for w in r['extra']]==[13,14,15],'curriculum')
    rows=[p for w in r['extra'] for p in w['port']]
    req(len(rows)==r['training_slots']==36,'equal teacher slots')
    train_doses=train_deliveries=0
    for p in [x for w in r['pretrain'] for x in w['port']]+rows:
        req(p['mode'] in ('observe','flat','B','C','CB'),'learning arm')
        req(p['updated'] or p['status']=='native_no_update','no synthetic credit')
        if p['status'] in ('acquired','revised','learned_zap'):
            req(p['updated'] and any(e['spikes'] and e['mesh_tags'] and e['energy']>=.25 for e in p['local_events']),'unwitnessed update')
        if p in rows:
            for w in p['windows']:
                a,b=verify_window(w,p['mode']);train_deliveries+=a;train_doses+=b
    qualified=pairs(r['qualification'])
    req(qualified==r['qualification_pairs'] and r['prequalified']==(qualified['n']==8 and qualified['both_exact']==8),'qualification gate')
    for key in ('qualification','pre','final'):
        panel=r[key];req(len(panel)==16 and len({x['key'] for x in panel})==16,'held panel')
        mode='observe' if key=='qualification' else arm
        for x in panel:
            req(x['exact']==is_exact(x),'exact and EOS')
            for w in x['port_windows']:verify_window(w,mode)
    for k in ('pre','final'):req(pairs(r[k])==r[k+'_pairs'],'paired endpoint')
    final=r['final'];old=[q for q in final if int(q['key'][1])//2==SEEDS[seed]];new=[q for q in final if q not in old]
    old_acquired={q['key'] for q in r['qualification'] if q['exact'] and int(q['key'][1])//2==SEEDS[seed]}
    old_retained=sum(q['exact'] and q['key'] in old_acquired for q in old)
    return dict(seed=seed,arm=arm,qualified=r['prequalified'],initial=r['initial'],pretrained=r['pretrained'],pretrained_W=r['pretrained_W'],
        hkb_before=before.fingerprint(),hkb_after=after.fingerprint(),pages_before=len(before.pages),pages_after=len(after.pages),
        protected=len(protected),protected_exact=True,
        qualification_exact=sum(q['exact'] for q in r['qualification']),pre_exact=sum(x['exact'] for x in r['pre']),
        final_exact=sum(q['exact'] for q in final),old_retained=old_retained,old_acquired=len(old_acquired),new_exact=sum(q['exact'] for q in new),
        natural_eos=sum(q['finish']=='learned_eos' for q in final),first_pairs=r['final_pairs']['correct_first'],
        exact_pairs=r['final_pairs']['both_exact'],lexical_pairs=r['final_pairs']['both_non_eos_distinct_exact'],lexical_total=r['final_pairs']['both_non_eos_distinct'],
        second_reached=sum(p['reached_second'] for p in r['final_pairs']['rows']),
        distinct_spike_pairs=sum(p['different_spikes'] for p in r['final_pairs']['rows']),
        distinct_mesh_pairs=sum(p['different_mesh'] for p in r['final_pairs']['rows']),
        train_ticks=r['pretrained_ticks']+r['extra_training_ticks'],extra_ticks=r['extra_training_ticks'],
        eval_ticks=sum(q['ticks'] for k in ('qualification','pre','final','raw_stock') for q in r[k])-(sum(q['ticks'] for q in r['qualification']) if arm=='stock' else 0),
        teacher_slots=len(rows),actual_native_updates=sum(p['updated'] for p in rows),actual_W_changed=r['pretrained_W']!=r['trained_W'],
        memory_status=dict(Counter(p['status'] for p in rows)),train_port_deliveries=train_deliveries,train_nonzero_doses=train_doses)

def combine(rows):
    req(len({(r['seed'],r['arm']) for r in rows})==len(rows),'duplicate owner arm')
    results=[]
    for seed in SEEDS:
        s=[r for r in rows if r['seed']==seed]
        complete={r['arm'] for r in s}==set(ARMS)
        matched=complete and all(len({r[k] for r in s})==1 for k in ('initial','pretrained','pretrained_W','hkb_before'))
        results.append(dict(seed=seed,complete=complete,matched=matched,qualified=matched and all(r['qualified'] for r in s)))
    seeds_initial={seed:{r['initial'] for r in rows if r['seed']==seed} for seed in SEEDS}
    distinct=all(len(s)==1 for s in seeds_initial.values()) and len(set.union(*seeds_initial.values()))==len(SEEDS)
    return dict(owners=rows,pairs=results,distinct_seed_initial_fingerprints=distinct,promotion=False,
        preliminary='Only matched qualified owners permit paired conclusions. No automatic production promotion.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipts',nargs='+',type=Path);a=p.parse_args()
    print(json.dumps(combine([verify(json.loads(x.read_text())) for x in a.receipts]),indent=2))
