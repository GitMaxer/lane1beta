"""Aggregate only verified results. Independent source tuples, not surfaces,
are the primary statistical units. No inferred or partial unrecorded ticks."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np

def load(p):return json.loads(Path(p).read_text())
def rows(a):return {r['case_id']:r for r in a['post']['rows']}
def physical_equal(a,b):return a.get('observed_receipt_sha256')==b.get('observed_receipt_sha256') and a.get('surface_ids')==b.get('surface_ids') and a.get('decision_ids')==b.get('decision_ids')

def source_pre(d):
    if d.get('status')!='ready':return dict(seed=d.get('seed'),status=d.get('status'),error=d.get('error'))
    cb=d['source']['codebook'];R={tuple(r['visible']):r for r in d['cases']}
    ans=dict(seed=d['source']['seed'],policies={},stages=[])
    for i in range(3):
        q={}
        for group in ('mixed','rotated','protected','outside'):
            x=[r for r in R.values()if r['revision_group']==group]
            q[group]=dict(n=len(x),global_correct=sum(r['source_expected'][i]==r['expected'][i]for r in x))
            for pol in ('local_source_state','local_cal_source_state'):
                if not x or pol not in x[0]:continue
                q[group][pol+'_correct']=sum(r[pol][i]is not None and cb[r[pol][i]]==r['expected'][i]for r in x)
                q[group][pol+'_refused']=sum(r[pol][i]is None for r in x)
        ans['stages'].append(q)
    for pol,s in d['source'].get('local_audit',{}).items():
        a,b,c=[{tuple(r[0]):r for r in ss['rows']}for ss in s]
        old=[k for k in a if k[2]!=1 or k[0]==2]
        ans['policies'][pol]=dict(protected_n=len(old),protected_exact=sum(a[k]==b[k]for k in old),restored_semantic=sum(a[k][1:5]==c[k][1:5]for k in a),restored_n=len(a),guards=[ss['guards']for ss in s])
    return ans

def selective(d):
    by={r['key']:r for r in d.get('cases',[])}
    base=rows(d['arms']['M0'])if 'M0'in d.get('arms',{})else{}
    ref=rows(d['arms']['M1'])if 'M1'in d.get('arms',{})else{}
    out=dict(seed=d['seed'],status=d['status'],mode=d['mode'],train_ticks=d.get('train_ticks',0),arms={},errors=d.get('error'),source_revisions=d.get('source',{}).get('real_revisions'))
    for mode,a in {**d.get('arms',{}),**d.get('repair_arms',{})}.items():
        p=a['post'];rs=rows(a);groups={}
        for g in ('mixed','rotated','protected','outside'):
            k=[i for i in rs if by[i]['revision_group']==g]
            if not k:continue
            correct=[i for i in k if rs[i]['completed_correct']]
            st={tuple(by[i]['visible'])for i in k}
            complete=sum(all(i in correct for i in k if tuple(by[i]['visible'])==s)for s in st)
            groups[g]=dict(n=len(k),correct=len(correct),content_exact=sum(rs[i]['content_exact']for i in k),first_eventful=sum(bool(rs[i]['raw_decisions']and rs[i]['raw_decisions'][0]['eventful'])for i in k),second_eventful=sum(len(rs[i]['raw_decisions'])>1 and rs[i]['raw_decisions'][1]['eventful']for i in k),tuples=len(st),both_forms_correct=complete,unknown=sum(rs[i]['observed_output'].strip()=='unknown' and rs[i]['learned_eos']for i in k),eos=sum(rs[i]['learned_eos']for i in k),physical_exact_vs_M0=sum(i in base and physical_equal(rs[i],base[i])for i in k),physical_exact_vs_M1=sum(i in ref and physical_equal(rs[i],ref[i])for i in k))
        out['arms'][mode]=dict(n=p['case_count'],exact=p['completed_correct'],content_exact=p['content_exact'],eos=p['learned_eos'],ticks=p['physical_ticks'],groups=groups,
                               route_status=Counter(x.get('status','absent')for x in a.get('transport',[])))
    out['verified_ticks']=out['train_ticks']+sum(x['ticks']for x in out['arms'].values())
    if base:
        out['frozen_M0_rescore_M1']={g:sum(base[i]['observed_output'].strip()==r['expected'][1] and base[i]['learned_eos']for i,r in by.items()if i in base and r['revision_group']==g)for g in ('mixed','rotated','protected','outside')}
    return out

def ordered(d):
    out=dict(seed=d['seed'],status=d['status'],error=d.get('error'),train_ticks=d.get('train_ticks',0),cal=d.get('cal',{}).get('completed_correct'),cal_n=d.get('cal',{}).get('case_count'),cal_ticks=d.get('cal',{}).get('physical_ticks',0),bank=d.get('qualified_bank_size'),arms={},comparisons={},interactions={})
    by={r['prompt']:r for r in d.get('combined',[])}
    tr={};rs={}
    for mode,a in d.get('arms',{}).items():
        tr[mode]={r['prompt']:r for r in a['transport']};rs[mode]=rows(a)
        q=[r for r in a['transport']if r['qualified']]
        p=a['post'];sel=[by[r['prompt']]['key']for r in q]
        key_to={r['key']:r for r in d.get('combined',[])}
        def token_summary(ids):
            records=[rs[mode][k]for k in ids];targets=[[d['score_ids'][z]for z in key_to[k]['states']]for k in ids]if 'score_ids'in d else []
            return dict(first_correct=sum(v['surface_ids'][:1]==t[:1]for v,t in zip(records,targets)),second_correct=sum(v['surface_ids'][1:2]==t[1:2]for v,t in zip(records,targets)),both_tokens=sum(v['surface_ids']==t for v,t in zip(records,targets)),immediate_eos=sum(v['immediate_eos']for v in records),no_mesh_event=sum(v['finish_reason']=='no_mesh_event'for v in records))
        out['arms'][mode]=dict(n=p['case_count'],qualified=len(q),correct=p['completed_correct'],qualified_correct=sum(rs[mode][k]['completed_correct']for k in sel),eos=p['learned_eos'],ticks=p['physical_ticks'],tokens=token_summary(list(rs[mode])),qualified_tokens=token_summary(sel))
    def compare(A,B,order):
        if A not in tr or B not in tr:return None
        a,b=tr[A],tr[B];allq=[p for p in a if p in b and a[p]['qualified']and b[p]['qualified']]
        c=dict(n=len(allq),same_mesh=0,same_motor=0,same_l5=0,same_son=0,correct_order_contract=0,both_eventful=0,first_score_diff=0,first_argmax_diff=0,first_vocab_margin_delta=[])
        for p in allq:
            x,y=a[p],b[p];c['same_mesh']+=x.get('mesh_query_sha')==y.get('mesh_query_sha');c['same_motor']+=x['step_inputs'][-1]==y['step_inputs'][-1];c['same_l5']+=x.get('l5_sha')==y.get('l5_sha');c['same_son']+=x.get('son_sha')==y.get('son_sha')
            c['correct_order_contract']+=x['step_inputs'][:2]==(list(reversed(y['step_inputs'][:2]))if order else y['step_inputs'][:2])
            if not x.get('scores')or not y.get('scores'):continue
            u,v=x['scores'][0],y['scores'][0]
            if not u['eventful']or not v['eventful']:continue
            c['both_eventful']+=1;c['first_score_diff']+=u['score_sha']!=v['score_sha'];c['first_argmax_diff']+=u['argmax']!=v['argmax']
            i,j=(d['score_ids'][z]for z in by[p]['states'])
            m=lambda q:q['scores'][str(i)]-q['scores'][str(j)]
            c['first_vocab_margin_delta'].append(m(u)-m(v))
        v=c.pop('first_vocab_margin_delta');c['mean_first_margin_delta']=float(np.mean(v))if v else None
        return c
    for A,B,order in [('AB_A','BA_A',True),('AB_B','BA_B',True),('AB_A','AB_B',False),('BA_A','BA_B',False)]:
        c=compare(A,B,order)
        if c is not None:out['comparisons'][A+'__'+B]=c
    for names in [('AB_A','AZ_A','ZB_A','SUM_A'),('BA_A','BZ_A','ZA_A','SUM_A')]:
        if not all(name in tr for name in names):continue
        vals=[];n=0;bad=0;eventless=0
        for p in set.intersection(*(set(tr[name])for name in names)):
            Q=[tr[name][p]for name in names]
            if not all(q['qualified']for q in Q):continue
            n+=1
            if len({(q['mesh_query_sha'],q['step_inputs'][-1],q['l5_sha'],q['son_sha'])for q in Q})!=1:bad+=1;continue
            if not all(q.get('scores') and q['scores'][0]['eventful']for q in Q):eventless+=1;continue
            i,j=(d['score_ids'][z]for z in by[p]['states'])
            mar=[q['scores'][0]['scores'][str(i)]-q['scores'][0]['scores'][str(j)]for q in Q]
            vals.append(mar[0]-mar[1]-mar[2]+mar[3])
        out['interactions']['__'.join(names)]=dict(qualified=n,control_mismatch=bad,eventless=eventless,measured=len(vals),values=vals,mean=float(np.mean(vals))if vals else None)
    out['verified_ticks']=out['train_ticks']+out['cal_ticks']+sum(a['ticks']for a in out['arms'].values())
    return out

def pair(d,parent=None,enc=None):
    ans=dict(seed=d['seed'],status=d['status'],qualified=d.get('qualified'),error=d.get('error'),arms={},verified_ticks=0,scope=d.get('scope'),phase_projection=d.get('phase_projection'),strict_bank=d.get('strict_bank'),cal_selected_bank=d.get('cal_selected_bank'),state_compatible_bank=d.get('source_compatible_bank'),donor_counts=d.get('certified_donor_counts'),training=d.get('training'),held_reverse=d.get('held_reverse'),held_new_context=d.get('held_new_context'))
    for k,a in d.get('arms',{}).items():
        rec=dict(status=a['status'],train_ticks=a['train_ticks'],retained=a.get('retained'),old_correct=a.get('old_correct'),lost=a.get('lost'),joint={},weight_dose=sum(w.get('spiking_readout_applied_delta_norm_sum',0.)for w in a.get('weights',[])),spiking_updates=sum(w.get('spiking_token_updates',0)for w in a.get('weights',[])))
        tt=a.get('train_transport',[])
        rec['path_train_count']=sum('path_sha'in t for t in tt);rec['path_angles']=[t.get('path_angle')for t in tt if 'path_sha'in t]
        rec['train_prep_hashes']=[(t.get('prompt'),t.get('step_inputs'),t.get('path_common_sha'))for t in tt]
        for m,v in a.get('joint',{}).items():
            P=v['post'];targets={r['key']:enc(r['expected'])for r in parent['combined']}if parent is not None and enc is not None else {}
            def per_family(f):
                R=[r for r in P['rows']if r['family_id']==f];q=dict(n=len(R),correct=sum(r['completed_correct']for r in R),eos=sum(r['learned_eos']for r in R),immediate_eos=sum(r['immediate_eos']for r in R),no_mesh_event=sum(r['finish_reason']=='no_mesh_event'for r in R))
                if targets:
                    q.update(first_correct=sum(r['surface_ids'][:1]==targets[r['case_id']][:1]for r in R),second_correct=sum(r['surface_ids'][1:2]==targets[r['case_id']][1:2]for r in R),both_tokens=sum(r['surface_ids']==targets[r['case_id']]for r in R))
                return q
            rec['joint'][m]=dict(ticks=P['physical_ticks'],by_family={f:per_family(f)for f in ('train_pair','held_reverse','held_context')})
        rec['ticks']=rec['train_ticks']+sum(v['ticks']for v in rec['joint'].values())+a.get('retention',{}).get('physical_ticks',0)
        ans['verified_ticks']+=rec['ticks'];ans['arms'][k]=rec
    return ans

def main(folder,assets=None):
    enc=None
    if assets is not None:
        from ..blue_wave18_ca3_source_gate.native_dynamic import codec
        enc,_=codec(Path(assets))
    folder=Path(folder);d=dict(selective=[],source_pre=[],ordered=[],pair_learning=[],path_pilots=[],hmt4=[],verified_ticks=0)
    for p in sorted(folder.glob('select*_pre.json')):
        d['source_pre'].append(source_pre(load(p)))
    for p in sorted(folder.glob('select*_geometry.json'))+sorted(folder.glob('select*_typed.json')):
        r=selective(load(p));d['selective'].append(r);d['verified_ticks']+=r['verified_ticks']
    for p in sorted(folder.glob('ordered*.json')):
        if p.name.endswith('_hmt4.json'):
            H=load(p);r=dict(seed=H['seed'],status=H['status'],ticks=H['native_ticks'],rows=H['rows']);d['hmt4'].append(r);d['verified_ticks']+=r['ticks']
        elif p.name.endswith('_pair_learning.json'):
            parent=p.with_name(p.name.replace('_pair_learning',''));r=pair(load(p),load(parent)if parent.exists()else None,enc);d['pair_learning'].append(r);d['verified_ticks']+=r['verified_ticks']
        elif '_raw'not in p.name and not p.name.endswith('_preflight.json'):
            r=ordered(load(p));d['ordered'].append(r);d['verified_ticks']+=r['verified_ticks']
    for p in sorted(folder.glob('*pathpilot*.json')):
        if p.name.endswith('_pair_learning.json'):
            parent=p.with_name(p.name.replace('_pair_learning',''));r=pair(load(p),load(parent)if parent.exists()else None,enc);d['pair_learning'].append(r);d['verified_ticks']+=r['verified_ticks'];continue
        x=load(p)
        if 'cal_history'not in x:continue
        r=dict(seed=x['seed'],status=x['status'],shape=x['shape'],speech_representation=x.get('speech_representation'),train_ticks=x.get('train_ticks',0),bank=x.get('qualified_bank_size'),bank_states=x.get('bank_states'),pair_learning_status=x.get('pair_learning_status'),error=x.get('error'),cal=[dict(n=q['case_count'],exact=q['completed_correct'],eos=q['learned_eos'],immediate_eos=q['immediate_eos'],ticks=q['physical_ticks'],no_mesh_event=sum(z['finish_reason']=='no_mesh_event'for z in q['rows']))for q in x['cal_history']])
        r['verified_ticks']=r['train_ticks']+sum(q['ticks']for q in r['cal']);d['path_pilots'].append(r);d['verified_ticks']+=r['verified_ticks']
    d['recovery']=[]
    for p in sorted(list(folder.glob('joint_recovery*.json'))+list(folder.glob('joint_metabolic*.json'))):
        x=load(p)
        def probe(a):
            r={}
            for k,q in a.items():
                if k not in ('single','joint'):continue
                r[k]=dict(n=q['case_count'],exact=q['completed_correct'],content_exact=q['content_exact'],eos=q['learned_eos'],no_mesh_event=sum(z['finish_reason']=='no_mesh_event'for z in q['rows']),first_eventful=sum(bool(z['raw_decisions'] and z['raw_decisions'][0]['eventful'])for z in q['rows']),second_attempted=sum(len(z['raw_decisions'])>1 for z in q['rows']),second_eventful=sum(len(z['raw_decisions'])>1 and z['raw_decisions'][1]['eventful']for z in q['rows']),ticks=q['physical_ticks'])
            return r
        r=dict(seed=x['seed'],file=p.name,status=x['status'],error=x.get('error'),train_ticks=x.get('train_ticks',0),cal_exact=x.get('cal',{}).get('completed_correct'),cal_ticks=x.get('cal',{}).get('physical_ticks',0),pre_phys=x.get('pre_joint_physiology'),pre=probe(x.get('pre_joint',{})),stages=[])
        r['verified_ticks']=r['train_ticks']+r['cal_ticks']+sum(z['ticks']for z in r['pre'].values())
        for s in x.get('stages',[]):
            a=dict(wave=s['wave'],train_ticks=s['train_ticks'],physiology=s.get('physiology'),weights=s.get('weights'),arms={k:probe(v)for k,v in s['arms'].items()})
            r['verified_ticks']+=a['train_ticks']+sum(v['ticks']for q in a['arms'].values()for v in q.values())
            r['stages'].append(a)
        d['verified_ticks']+=r['verified_ticks'];d['recovery'].append(r)
    d['paced']=[]
    for p in sorted(folder.glob('paced_joint*.json')):
        x=load(p)
        r=dict(seed=x['seed'],status=x['status'],error=x.get('error'),train_ticks=x.get('train_ticks',0),cal_exact=x.get('cal',{}).get('completed_correct'),cal_ticks=x.get('cal',{}).get('physical_ticks',0),release_floor=x.get('release_floor'),accepted_lessons=x.get('accepted_lessons'),retained=x.get('retained'),old_correct=x.get('old_correct'),bursts=[])
        r['verified_ticks']=r['train_ticks']+r['cal_ticks']
        for b in x.get('bursts',[]):
            r['bursts'].append(dict(burst=b['burst'],accepted=b.get('accepted'),ticks=b['ticks'],release=b.get('release'),guard_exact=b.get('guard',{}).get('completed_correct'),guard_n=b.get('guard',{}).get('case_count'),guard_ticks=b.get('guard',{}).get('physical_ticks',0),rollback_exact=b.get('rollback_exact'),phys=b.get('phys')))
            r['verified_ticks']+=b['ticks']+b.get('guard',{}).get('physical_ticks',0)
        for k in ('retention','joint'):
            if k in x:
                q=x[k];r[k]=dict(n=q['case_count'],exact=q['completed_correct'],eos=q['learned_eos'],ticks=q['physical_ticks'],no_mesh_event=sum(z['finish_reason']=='no_mesh_event'for z in q['rows']))
                r['verified_ticks']+=q['physical_ticks']
        d['verified_ticks']+=r['verified_ticks'];d['paced'].append(r)
    for name in ('local_fast','bidirectional_source','bidirectional_source_v2'):
        p=folder/(name+'.json')
        if not p.exists():continue
        records=load(p)
        out=[]
        for r in records:
            if 'policies'not in r:out.append(r);continue
            summary=dict(seed=r['seed'],policies={})
            for pol,v in r['policies'].items():
                q={k:vv for k,vv in v.items()if k!='stages'}
                q['stages']=[]
                for stage in v['stages']:
                    rows=stage['rows'];truth=lambda z:z.get('truth',z.get('held_state'))
                    groups={}
                    for g,pred in (('mixed_or_resolved',lambda k:k[2]==1 and k[0]==0),('rotated_or_conflict',lambda k:k[2]==1 and k[0]==1),('protected',lambda k:k[2]==1 and k[0]==2),('outside',lambda k:k[2]!=1)):
                        rr=[z for z in rows if pred(z['key'])]
                        groups[g]=dict(n=len(rr),correct=sum(z['state']==truth(z)for z in rr),refused=sum(z['state']is None for z in rr))
                    q['stages'].append(dict(**{k:vv for k,vv in stage.items()if k!='rows'},groups=groups))
                summary['policies'][pol]=q
            out.append(summary)
        d[name]=out
    for name in ('prior_locality','prior_locality_v2'):
        p=folder/(name+'.json')
        if p.exists():d[name]=load(p)
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--assets',type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(main(a.folder,a.assets),indent=2,allow_nan=False))
