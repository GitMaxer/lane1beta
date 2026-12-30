#!/usr/bin/env python3
"""Exact native CA3 bank reconstruction and detached precleanup writer contrast.

Every row is from actual native ca3_write receipts; verify the production
framed full-bank digest on both sides of *every* write. The alternative
precleanup admission calculation uses the exact reconstructed same writer-time
bank, but does not execute a native counterfactual, propagate a new row,
change a response, or establish efficacy. Source counterparts are matched
only by fixed prospective source key suffix across A/B question facets.
"""
import argparse,collections,hashlib,json,math,struct
from pathlib import Path
import numpy as np
from audit_native_v3 import iter_receipts,unpack,req

T=.985

def digest_bank(a):
    req(a.dtype==np.float32 and a.ndim==2 and a.shape[1]==64,'actual bank shape/dtype')
    # trainer_handoff.data_sha256 framing for one dense CPU float32 tensor.
    raw=str(('torch.float32',tuple(a.shape))).encode('ascii')+b'\0'+hashlib.sha256(a.tobytes(order='C')).digest()
    h=hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0');h.update(b't');h.update(struct.pack('>Q',len(raw)));h.update(raw);return h.hexdigest()

def unit(a):
    x=np.asarray(a,dtype=np.float64).reshape(-1);n=np.linalg.norm(x);req(x.shape==(64,)and n>1e-12,'nonzero 64D writer cue');return x/n

def dist(a,b):return float(np.linalg.norm(unit(a)-unit(b)))

def shadow(bank,q):
    if len(bank)==0:return dict(nearest=None,cosine=None,would_append=True)
    x=unit(q);scores=bank.astype(np.float64)@x;i=int(np.argmax(scores));return dict(nearest=i,cosine=float(scores[i]),would_append=bool(scores[i]<T))

def run(path):
    owners={};preps={};pending=None;clean=[];selected=None;done=set();terms={};pairs={};panels={};rows=0
    for r in iter_receipts(path):
        rows+=1;st=r['stage']
        if st=='hmce_begin':pending=r;clean=[];selected=None
        elif st=='hmce_cleanup':clean.append(r)
        elif st=='hmce_selected':selected=r
        elif st=='train_query':
            k=(r['order'],r['arm'],r['wave'],r['lesson'],r['key']);req(k not in preps,'unique actual train source')
            req(pending is not None and pending['train'] and pending['source']==selected['source']==r['key'] and selected['selected_query']['sha256']==r['q']['sha256'] and len(clean)==selected['cleanup_calls'],'actual source prep/selected query join')
            req(all(x['source']==r['key'] for x in clean),'exact cleanup source scope')
            preps[k]=dict(q=r['q'],selected=selected,clean=tuple(clean),raw_sha=pending['raw_sha'],prompt_ids=pending['prompt_ids'])
        elif st=='ca3_write':
            g=(r['order'],r['arm']);k=(*g,r['wave'],r['lesson'],r['key']);p=preps.pop(k);n=r['n_before'];o=owners.setdefault(g,dict(bank=np.empty((0,64),np.float32),writes=[],sources=collections.defaultdict(list),first_rows=collections.defaultdict(set),first_last={}))
            bank=o['bank'];req(len(bank)==n and digest_bank(bank)==r['bank_before'],'reconstructed exact full native bank before each write')
            q=unpack(r['q']);prep=unpack(p['q']);req(np.max(np.abs(q-prep))<2e-7,'real writer query joins native selected preparation within normalization precision')
            i=r['selected'];new=r['n_after']-n;req(new in(0,1)and 0<=i<r['n_after'],'native writer row contract')
            actual_old=r['old_candidate'];scores=bank.astype(np.float64)@q.astype(np.float64)
            if n:
                req(actual_old is not None and r['old_candidate_pole']['sha256']==hashlib.sha256(bank[actual_old].tobytes()).hexdigest(),'actual reported nearest row exact bytes')
                req(abs(float(scores[actual_old])-r['old_cosine'])<2e-6 and float(scores.max()-scores[actual_old])<2e-6,'actual nearest score/max within precision')
                req((new==0)==(r['old_cosine']>=T),'actual native .985 merge decision below capacity')
            else:req(actual_old is None and r['old_cosine'] is None and new==1,'actual first row allocation')
            req(new==0 and i==actual_old or new==1 and i==n,'actual native merge/append row')
            # Exact chosen prep cleanup input; neither source contains teacher
            # target bytes in this path. Fallback only retained as separate reason.
            positive=[x for x in p['clean']if not x['no_match'] and x['top_index'] is not None and x['top_index']>=0]
            c=positive[0] if len(positive)==1 and len(p['selected']['indices'])==1 else None
            old_pole=bank[actual_old].copy()if actual_old is not None else None
            if c is not None:
                req(c['top_index']==p['selected']['indices'][0] and c['selected']['sha256']==p['selected']['poles'][0]['sha256'],'exact positive cleanup returned native row')
                actual=unpack(c['actual']);v=unpack(c['raw']);candidate=shadow(bank,actual);raw_candidate=shadow(bank,v)
                pre_nearest=dist(actual,old_pole)if old_pole is not None else None;writer_nearest=dist(q,old_pole)if old_pole is not None else None
            else:actual=None;candidate=None;raw_candidate=None;pre_nearest=None;writer_nearest=None
            phase=r['key'].split('-',1)[0];first=g[0][0];suffix=r['key'].split('-',1)[1]
            item=dict(wave=r['wave'],lesson=r['lesson'],source=r['key'],source_sha=p['raw_sha'],phase=phase,selected=i,old_candidate=actual_old,old_cosine=r['old_cosine'],new=bool(new),native_q_sha=r['q']['sha256'],prep_q_sha=p['q']['sha256'],prep_writer_max_abs=float(np.max(np.abs(q-prep))),prep_selected_row=p['selected']['indices'][0]if len(p['selected']['indices'])==1 else None,old_row_exact_writer_q=bool(old_pole is not None and np.array_equal(q,old_pole)),precleanup_actual_sha=c['actual']['sha256']if c is not None else None,precleanup_raw_sha=c['raw']['sha256']if c is not None else None,precleanup_actual_direct_shadow=candidate,precleanup_raw_direct_shadow=raw_candidate,precleanup_actual_to_actual_writer_nearest_distance=pre_nearest,writer_to_actual_writer_nearest_distance=writer_nearest,bank_before=r['bank_before'],bank_after=r['bank_after'])
            if phase==first:
                o['first_rows'][i].add(suffix);o['first_last'][suffix]=(i,actual.copy()if actual is not None else None,q.copy());
            else:
                counterpart=o['first_last'].get(suffix);req(counterpart is not None,'fixed counterpart question facet in first phase')
                pi,pa,pq=counterpart;existed=i in o['first_rows'];
                item.update(first_phase_row=pi,second_uses_first_phase_row=existed,second_same_counterpart_row=i==pi,second_row_prior_sources=sorted(o['first_rows'].get(i,set())),counterpart_precleanup_actual_distance=dist(actual,pa)if actual is not None and pa is not None else None,counterpart_writer_q_distance=dist(q,pq),counterpart_writer_q_exact=bool(np.array_equal(q,pq)))
            pole=unpack(r['pole_after']).astype(np.float32);req(pole.shape==(64,),'native returned pole')
            if new:bank=np.concatenate((bank,pole.reshape(1,64)),axis=0);o['bank']=bank
            else:bank[i]=pole
            req(digest_bank(bank)==r['bank_after'],'reconstructed exact full native bank after each write')
            o['writes'].append(item);o['sources'][r['key']].append(item)
        elif st=='panel'and r.get('tag') in ('post-first','retention-first') and r.get('expected'):
            panels.setdefault((r['order'],r['arm'],r['tag']),{})[r['key']]=dict(exact=bool(r['exact']),eventful=bool(r['ranks']and r['ranks'][0]['eventful']),actual=r['actual']['decision_ids'])
        elif st=='arm_terminal'and r['status']=='COMPLETE':terms[(r['order'],r['mode'])]=r
        elif st=='arm_restored':done.add((r['order'],r['mode']))
    result={}
    for g,o in owners.items():
        if g not in done or g not in terms:continue
        writes=o['writes'];req(len(writes)==192,'complete two-phase actual chronology')
        second=[x for x in writes if x['phase']!=g[0][0]];first= [x for x in writes if x['phase']==g[0][0]];req(len(second)==len(first)==96,'fixed actual phase dose')
        positive=[x for x in second if x['precleanup_actual_direct_shadow']is not None];shadow_append=[x for x in positive if x['precleanup_actual_direct_shadow']['would_append']and not x['new']]
        # Per-source prior exact answers and actual corresponding new facet writer
        # row history; held answers have no corresponding training write, separate.
        old=panels[(g[0],g[1],'post-first')];after=panels[(g[0],g[1],'retention-first')];prior=[]
        for key,v in old.items():
            if not v['exact']:continue
            newkey=g[0][1]+'-'+key.split('-',1)[1];newrows=o['sources'].get(newkey,[])
            prior.append(dict(source=key,retained=after[key]['exact'],after_eventful=after[key]['eventful'],after_ids=after[key]['actual'],new_facet_train_rows=len(newrows),new_facet_used_same_counterpart_row=sum(x['second_same_counterpart_row']for x in newrows)))
        def med(field,rs):
            v=[x[field]for x in rs if x.get(field)is not None];return float(np.median(v))if v else None
        result['/'.join(g)]=dict(first_writes=len(first),second_writes=len(second),rows_after_first=len(o['first_rows']),rows_after_second=len(o['bank']),positive_second_cleanup=len(positive),second_new_actual=sum(x['new']for x in second),second_on_first_phase_row=sum(x['second_uses_first_phase_row']for x in second),second_on_counterpart_first_row=sum(x['second_same_counterpart_row']for x in second),second_exact_old_writer_q=sum(x['old_row_exact_writer_q']for x in second),same_prep_writer_row=sum(x['prep_selected_row']==x['selected']for x in positive),actual_direct_shadow_append_but_native_merge=len(shadow_append),raw_direct_shadow_append_but_native_merge=sum(x['precleanup_raw_direct_shadow']['would_append']and not x['new']for x in positive),median_actual_precleanup_to_actual_writer_old=med('precleanup_actual_to_actual_writer_nearest_distance',second),median_writer_to_actual_writer_old=med('writer_to_actual_writer_nearest_distance',second),median_counterpart_precleanup_distance=med('counterpart_precleanup_actual_distance',second),median_counterpart_writer_distance=med('counterpart_writer_q_distance',second),counterpart_writer_exact=sum(x['counterpart_writer_q_exact']for x in second),prior_exact_answers=prior,second_write_rows=second)
    return dict(scope='exact reconstructed native whole bank before/after real writes; direct precleanup writer threshold shadow detached, no alternate trajectory or acquired knowledge claim',rows_read=rows,writer_merge_threshold=T,arms=result)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k,v in d['arms'].items():print(k,{x:y for x,y in v.items()if x not in ('second_write_rows','prior_exact_answers')})
if __name__=='__main__':main()
