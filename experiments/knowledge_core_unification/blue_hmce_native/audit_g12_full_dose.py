#!/usr/bin/env python3
"""Prospective G12 full-run independent dose, paired-role and retention audit.

Use real recorded writer scalars/physical frames, full-vocab native decisions,
not nominal lesson count alone. Read-only paired source comparison on literal
role/orientation/facet/template; no learned role or hidden target authority.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from audit_native_v3 import iter_receipts,req,score,unpack

EOS=50256
DOSE_FIELDS={'W_applied':'w_applied','mesh_encoder_applied':'actual_applied_norm','temporal_applied':'temporal_applied','mesh_applied':'mesh_applied'}

def same(x,y):return bool(x==y)
def distance(x,y):
    a,b=unpack(x).reshape(-1),unpack(y).reshape(-1);n,m=np.linalg.norm(a),np.linalg.norm(b)
    return float(np.linalg.norm(a/n-b/m))if n>1e-12 and m>1e-12 else None

def compact(r):
    ranks=r['ranks'];req(ranks,'actual native score receipts');[score(x)for x in ranks]
    actual=r['actual'];ids=actual['decision_ids'];first=ranks[0];target=r['expected'];q=[e for e in r['events']if e['stage']=='selected_query'];read=[e for e in r['events']if e['stage']=='decoder_component'and e['pos']==0]
    req(len(q)==1 and read,'actual first query/read observed')
    return dict(source=r['key'],category=r['category'],expected=target,ids=ids,first_eventful=bool(first['eventful']),first_correct=bool(target and first['eventful']and first['winner']==target[0]),learned_eos=bool(actual['learned_eos']),premature_eos=bool(ids and ids[0]==EOS),content_then_eos=bool(target and ids==target and actual['learned_eos']and actual['eventless_decisions']==0),exact=r['exact'],eventless_decisions=actual['eventless_decisions'],ticks=actual['physical_ticks'],first_score_sha=first['score_f32_sha256'],q=q[0]['q'],rows=q[0]['indices'],read=read[0]['read'])

def summary(xs):
    return dict(n=len(xs),known=sum(x['expected']is not None for x in xs),first_eventful=sum(x['first_eventful']for x in xs),first_correct=sum(x['first_correct']for x in xs),first_eventless=sum(not x['first_eventful']for x in xs),premature_eos=sum(x['premature_eos']for x in xs),learned_eos_flag=sum(x['learned_eos']for x in xs),content_then_eos=sum(x['content_then_eos']for x in xs),exact=sum(x['exact']is True for x in xs),native_free_ticks=sum(x['ticks']for x in xs))

def pair(x,y):
    return dict(sources=[x['source'],y['source']],categories=[x['category'],y['category']],expected_same=(x['expected']==y['expected'])if x['expected']and y['expected']else None,both_eventful=x['first_eventful']and y['first_eventful'],both_exact=x['exact']is True and y['exact']is True,same_selected_q=x['q']['sha256']==y['q']['sha256'],same_selected_row=x['rows']==y['rows'],same_first_read=x['read']['sha256']==y['read']['sha256'],same_first_score=x['first_score_sha']==y['first_score_sha'],selected_q_distance=distance(x['q'],y['q']),first_read_distance=distance(x['read'],y['read']))

def paired_sources(ps):
    # g12-{phase}-{category}-{pair index}-{orientation}-{role}-{template}
    out=collections.defaultdict(list);seen=collections.defaultdict(set)
    def add(k,j,x):
        if j not in ps:return
        z=tuple(sorted((x['source'],j)))
        if z in seen[k]:return
        seen[k].add(z);out[k].append(pair(x,ps[j]))
    for k,x in ps.items():
        p=k.split('-');req(len(p)==7 and p[0]=='g12','declared exact source counterpart key')
        y=p.copy();y[5]='recipient'if p[5]=='sender'else'sender';add(x['category']+'/query_role_swap','-'.join(y),x)
        y=p.copy();y[4]='1'if p[4]=='0'else'0';add(x['category']+'/participant_orientation_swap','-'.join(y),x)
        if x['category']=='train':
            y=p.copy();y[6]='1'if p[6]=='0'else'0';add('train_template_paraphrase','-'.join(y),x)
            y=p.copy();y[2]='known_paraphrase';y[6]='2';add('known_held_template_paraphrase','-'.join(y),x)
    def stat(rs):
        z={k:sum(r[k]for r in rs)for k in ('both_eventful','both_exact','same_selected_q','same_selected_row','same_first_read','same_first_score')};z['n']=len(rs)
        for k in ('selected_q_distance','first_read_distance'):
            vals=[r[k]for r in rs if r[k]is not None];z[k+'_median']=float(np.median(vals))if vals else None
        return z
    return {k:dict(summary=stat(v),pairs=v)for k,v in out.items()}

def run(path):
    start=None;terminal=None;cases={};dose={};physical={};train={};writer=collections.defaultdict(list);pair_credit=collections.defaultdict(list);frames=collections.defaultdict(list);panels=collections.defaultdict(dict);terms={};restored=set();rows=0;free_count=0;parity_count=0
    for r in iter_receipts(path):
        rows+=1;s=r['stage'];g=(r.get('order'),r.get('arm'));w=(*g,r.get('wave'))
        if s=='start':start=r;cases={x['key']:x for x in r['cases']}
        elif s=='writer':writer[w].append(r['receipt'])
        elif s=='native_pair_credit':pair_credit[w].append(r['actual'])
        elif s=='hmce_train_physical':
            z=unpack(r['spikes']);frames[w].append(dict(tick=r['tick'],phase=r['phase'],spikes=float(np.abs(z).sum())if z is not None else 0.))
        elif s=='hmce_train_physical_summary':physical[w]=r
        elif s=='training':train[w]=r
        elif s=='dose_summary':dose[w]=r
        elif s=='panel'and r.get('arm')is not None:
            free_count+=1;x=compact(r);req(x['expected']==(cases[x['source']]['response_ids']+[EOS]if cases[x['source']]['response_ids']else None),'full expected native response from supervised inventory only');panels[(*g,r['tag'])][r['key']]=x
        elif s=='panel'and r.get('parity_arm')is not None:parity_count+=1
        elif s=='arm_terminal':terms[g]=r
        elif s=='arm_restored':restored.add(g)
        elif s=='terminal':terminal=r
    req(start is not None and terminal is not None and terminal['status']in('COMPLETE','MECHANICAL_COMPLETE'),'complete actual native run')
    # The prospective full3577 design is checked against actual source inventory,
    # sham map, all five arm orders, exact wave lesson IDs, and total dose.
    if start['seed']==3577 and not start['mechanical']:
        f=Path(__file__).with_name('G12_FULL_3577_PROTOCOL.json');p=json.loads(f.read_text());root=f.parent
        req(all(hashlib.sha256((root/k).read_bytes()).hexdigest()==v for k,v in p['pins'].items()),'exact prospective full source/audit pins')
        req(start['orders']==[p['order']] and start['arms']==p['arms']and start['waves']==3 and start['sham_routes']==p['sham_routes'],'actual prospective full arms/orders/sham')
        req({k:x['raw_sha']for k,x in cases.items()}==p['source_raw_sha'],'same controlled independent seed corpus')
        req(list(terms)==[(p['order'],a)for a in p['arms']],'actual full fixed arm order')
        req(all(t['lessons']==p['lesson_source_order'][str(w[2])]for w,t in train.items()),'actual full fixed source lesson chronology')
        req(sum(r['lessons']for r in dose.values())==p['expected_lessons']and sum(r['physical_ticks']for r in dose.values())==p['expected_train_ticks']and sum(r['scored']+r['eventless']for r in dose.values())==p['expected_teacher_positions']and free_count+parity_count==p['expected_free_reads'],'actual prospective full total dose and source read count')
    result={}
    for g,t in terms.items():
        req(g in restored,'exact restored arm');ds=[]
        for w,r in sorted(dose.items()):
            if w[:2]!=g:continue
            wr=writer[w];pc=pair_credit[w];fr=frames[w];tr=train[w];pr=physical[w];n=r['lessons'];req(len(wr)==2*n and len(pc)==n and len(fr)==10*n==r['physical_ticks']==tr['physical_ticks']==pr['physical_ticks'],'actual native dose frame/teacher inventory')
            req(r['scored']==sum(x['scored']for x in wr)==tr['scored']and r['eventless']==tr['eventless'] and r['scored']+r['eventless']==2*n,'actual scored/eventless dose')
            req(sum(x['loss_status']=='scored'for ys in pc for x in ys)==r['scored'],'actual native pair loss/position receipt')
            req([x['tick']for x in fr]==list(range(pr['start_tick']+1,pr['end_tick']+1)),'contiguous physical native train frames')
            cs=collections.Counter();sp=collections.Counter()
            for x in fr:cs[x['phase']]+=1;sp[x['phase']]+=x['spikes']
            req(dict(cs)==pr['phase_counts']and all(abs(sp[k]-pr['phase_spike_proxy'][k])<1e-6 for k in sp),'actual physical proxy, no hardware energy claim')
            for key,field in DOSE_FIELDS.items():req(abs(r[key]-sum(float(x[field])for x in wr))<1e-10*max(1.,abs(r[key])),'actual scalar writer update dose '+key)
            ds.append(dict(wave=w[2],lessons=n,physical_ticks=len(fr),scored=r['scored'],eventless=r['eventless'],actual_native_updates=tr['native'],W_applied=r['W_applied'],mesh_encoder_applied=r['mesh_encoder_applied'],temporal_applied=r['temporal_applied'],mesh_applied=r['mesh_applied'],spike_proxy=sum(sp.values()),phase_counts=dict(cs),physical_energy_measured=False,admissions=r['actual_admissions'],new_rows=r['new_rows']))
        p0=panels[(*g,'post-first')];p1=panels[(*g,'retention-first')];req(set(p0)==set(p1),'paired specific old answers');prior=[k for k,x in p0.items()if x['exact']is True]
        old=[dict(source=k,category=p0[k]['category'],before_ids=p0[k]['ids'],after_ids=p1[k]['ids'],retained=p1[k]['exact']is True,after_eventful=p1[k]['first_eventful'])for k in prior]
        pstats={tag:{cat:summary([z for z in p.values()if z['category']==cat])for cat in sorted({z['category']for z in p.values()})}for (*arm,tag),p in panels.items()if tuple(arm)==g}
        pairs={tag:paired_sources(panels[(*g,tag)])for tag in ('post-first','retention-first','post-second')}
        total={k:sum(x[k]for x in ds)for k in ('lessons','physical_ticks','scored','eventless',*DOSE_FIELDS,'spike_proxy','admissions','new_rows')};total['actual_native_updates']={k:sum(x['actual_native_updates'].get(k,0)for x in ds)for k in sorted({k for x in ds for k in x['actual_native_updates']})}
        result['/'.join(g)]=dict(total_native_dose=total,per_wave=ds,panels=pstats,role_and_template_pairs=pairs,prior_exact=len(old),prior_retained=sum(x['retained']for x in old),prior_lost_eventless=sum(not x['retained']and not x['after_eventful']for x in old),conditional_retention=(sum(x['retained']for x in old)/len(old)if old else None),prior_specific=old,strict_first=t['strict_first_acquired'])
    matched={}
    for g in terms:
        if g[1]=='stock'or(g[0],'stock')not in terms:continue
        sg=(g[0],'stock');a=panels[(*sg,'post-first')];b=panels[(*g,'post-first')];c=panels[(*sg,'retention-first')];d=panels[(*g,'retention-first')];req(set(a)==set(b),'same source across controls');ks=[k for k in a if a[k]['exact']is True and b[k]['exact']is True]
        matched['/'.join(g)]=dict(n=len(ks),stock_retained=sum(c[k]['exact']is True for k in ks),candidate_retained=sum(d[k]['exact']is True for k in ks),sources=[dict(source=k,stock_after=c[k]['ids'],candidate_after=d[k]['ids'])for k in ks])
    return dict(scope='actual native training/update and physical frame dose, exactly paired source role/orientation/template free reads and acquired-specific old retention; no hardware energy or external target authority',rows=rows,seed=start['seed'],status=terminal['status'],actual_free_source_reads=free_count,actual_parity_reads=parity_count,arms=result,matched_prior_intersections=matched)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:{'dose':v['total_native_dose'],'prior':(v['prior_exact'],v['prior_retained']),'strict':v['strict_first']}for k,v in d['arms'].items()})
if __name__=='__main__':main()
