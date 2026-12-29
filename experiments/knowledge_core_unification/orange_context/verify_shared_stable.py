#!/usr/bin/env python3
"""Receipt-only verification, not execution/reconstruction of native owner."""
from pathlib import Path
import sys,json,math
from shared_pins import PINNED

def need(ok,msg):
    if not ok:raise ValueError(msg)

def check(x):
    need(x['status']=='complete' and x['source_pins']==PINNED,'incomplete arm/source pins');out={}
    for mode,a in x['arms'].items():
        need(a['complete']and a['root_restored']and len(a['lessons'])==4 and a['rows']==2 and a['facts']['events']==a['facts']['facts']==4,'stable row/fact split')
        need(tuple(l['sid']for l in a['lessons'])==tuple(x['train']),'frozen training schedule')
        root=x['root_sha'];rows={};ctx={};anchors={};residuals={};traces={};ticks=0;ambiguous=0;spiking=dendritic=0
        for j,l in enumerate(a['lessons'],1):
            need(l['before']==root and l['ticks']>0 and len(l['writes'])==1,'actual native wave chain');root=l['after'];ticks+=l['ticks'];w=l['writes'][0];i=x['inventory'][l['sid']];key=tuple(i['stable_key']);row=w['row'];ctx.setdefault(key,set()).add(i['visible_context']);rows.setdefault(key,row)
            prep=l['preparation'][0];slot=(key,i['visible_context'],i['operation']);anchors.setdefault(key,set()).add(prep['anchor_sha']);residuals.setdefault(key,set()).add(prep['residual_sha']);traces[slot]=w['actual_teacher_trace']
            need(rows[key]==row and w['source_bpe']==i['source_ids']and w['actual_teacher_trace']==i['answer_ids']+[50256]and prep['slot']==[list(key),i['visible_context'],i['operation']]and prep['slot_evidence'],'source/actual teacher event')
            spiking+=l['native_status']['module_updates']['spiking'];dendritic+=l['native_status']['module_updates']['dendritic']
            need(w['fact_counts']['events']==j and l['native_status']['episode_trace_status']==w['native_global_status'],'actual native event lineage')
            ambiguous+=w['native_global_status']=='ambiguous'
        need(len(set(rows.values()))==2 and all(len(c)==2 for c in ctx.values()) and all(len(x)==1 for x in anchors.values())and all(len(x)==2 for x in residuals.values())and len(traces)==4,'crossed stable identity rows and context-only axes')
        need(set(a['queries'])==set(x['train']+x['held']+x['negative']),'matched query inventory')
        correct=cue=negative_cue=unique=eventful=examined=matched=0;known_first_unique=known_first_cue=known_first_eventful=0
        for sid,q in a['queries'].items():
            i=x['inventory'][sid];target=i['answer_ids'];ids=i['source_ids']
            need(not target or not any(ids[j:j+len(target)]==target for j in range(len(ids)-len(target)+1)),'answer appears in input')
            prep=q['preparation'][0];need(prep['actual_source_ids']==ids and not q['writes'],'read-only source receipt')
            key=tuple(i['stable_key']);slot=(key,i['visible_context'],i['operation'])
            if sid not in x['negative']:
                need(prep['anchor_sha'] in anchors[key]and prep['slot']==[list(key),i['visible_context'],i['operation']]and prep['slot_evidence'],'query-only stable source binding')
                if q['mesh']:
                    known_first_unique+=q['reads'][0]['context']['trace_status']=='unique';known_first_cue+=q['mesh'][0]['cue_available'];known_first_eventful+=q['mesh'][0]['eventful']
            need(len(q['reads'])==len(q['mesh']),'actual mesh trace association')
            for r,m in zip(q['reads'],q['mesh']):
                need(r['pos']==m['position'] and m['physical_ticks']>0 and m['vocab_count']==50257,'actual full-vocabulary physical query')
                examined+=1;eventful+=m['eventful'];cue+=m['cue_available']
                c=r['context'];p=r['prefix'];need(len(p)==r['pos'],'actual prefix length')
                if c['trace_status']=='unique':
                    unique+=1;need(c['trace'][:r['pos']]==p and r['pos']<len(c['trace']),'future target/invalid committed prefix')
                    need(c['pole_idx']==rows[key] and c['trace']==traces[slot],'wrong stable fact trace or row')
                    if r['pos']==0 and m['cue_available']:need(r['cue_sha']==prep['selected_sha'],'onset cue is not actual selected anchor')
                if sid in x['negative']:
                    negative_cue+=m['cue_available'];need(not m['cue_available']and c['trace_status']!='unique','negative obtained source cue')
            for t in q['transport']:
                if t['changed']:
                    need(abs(t['cosine']-math.cos(.125))<3e-6 and abs(t['norm_before']-t['norm_after'])<3e-6,'matched context/sham angle');matched+=1
            expect=bool(i['answer'] is not None and q['output']==i['answer'] and q['finish_reason']=='learned_eos'and all(m['eventful']for m in q['mesh']))
            need(q['correct']==expect,'strict free answer');correct+=expect
        out[mode]=dict(training_ticks=ticks,spiking=spiking,dendritic=dendritic,stable_rows=len(rows),fact_events=4,global_ambiguous_events=ambiguous,stable_anchor_exact_cross_contexts=len(anchors),distinct_context_residuals=len(residuals),free_cases=len(a['queries']),correct=correct,actual_mesh_steps=examined,mesh_eventful=eventful,unique_fact_trace_reads=unique,apical_cues=cue,negative_apical_cues=negative_cue,known_first_unique=known_first_unique,known_first_cue=known_first_cue,known_first_eventful=known_first_eventful,matched_angle_read_transports=matched,free_ticks=sum(q['ticks']for q in a['queries'].values()))
    if set(x['arms'])=={'context','sham'}:
        a=x['arms']['context']['lessons'][0];b=x['arms']['sham']['lessons'][0]
        pa,pb=a['preparation'][0],b['preparation'][0];ta,tb=a['transport'][0],b['transport'][0];ma,mb=a['mesh'][0],b['mesh'][0]
        ca=a['native_status']['token_credit_receipts'][0];cb=b['native_status']['token_credit_receipts'][0]
        matched=(a['before']==b['before']==x['root_sha']and a['sid']==b['sid']and pa==pb and ta['raw']==tb['raw']and ta['changed']and tb['changed']and abs(ta['cosine']-tb['cosine'])<3e-6 and abs(ta['norm_before']-tb['norm_before'])<3e-6 and ma['frame_ticks']==mb['frame_ticks']and ca['target_token_id']==cb['target_token_id']and ca['prefix_ids']==cb['prefix_ids']==[])
        out['initial_fixed_root_pair']=dict(matched=matched,same_initial_owner=a['before']==b['before']==x['root_sha'],same_pre_transport=ta['raw']==tb['raw'],same_source_proposal=pa==pb,actual_input_changed=ma['input_sha']!=mb['input_sha'],features_changed=ma['feature_sha']!=mb['feature_sha'],full_scores_changed=ma['scores_sha']!=mb['scores_sha'],winner_changed=ca['predicted_before_update']!=cb['predicted_before_update'],predicted=[ca['predicted_before_update'],cb['predicted_before_update']],eventful=[ma['eventful'],mb['eventful']],frame_ticks=[ma['frame_ticks'],mb['frame_ticks']],angle_cosine=[ta['cosine'],tb['cosine']])
    return out
if __name__=='__main__':print(json.dumps(check(json.loads(Path(sys.argv[1]).read_text())),indent=2))
