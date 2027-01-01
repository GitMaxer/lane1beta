"""Posthoc scoring only, never imported by the native candidate or generation."""
from collections import Counter
import json,sys
from pathlib import Path
from scope_completion import observed_scope
def summarize(raw,live):
    raw=Path(raw);teach=json.load(open(raw/'teacher_A.json'));free=json.load(open(raw/'free.json'))
    l=json.load(open(live));owner=teach['owner']
    expected={observed_scope(owner,r['prompt']):r['target_ids']for r in teach['rows']}
    probes=l['records'];assert l['status']=='COMPLETE' and len(probes) in (15,18) and all(set(x)=={'stock','scoped'}for x in probes.values())
    retention=set(map(int,probes))==set(range(18,36))
    assert retention or set(map(int,probes))=={0,3,6,9,12,15,1,4,7,10,13,16,36,73,74}
    counts=Counter();arms={a:Counter()for a in ('stock','scoped')}
    groups={}
    for i,rs in probes.items():
        ix=int(i);scope=observed_scope(owner,free['rows'][ix]['prompt']);want=expected.get(scope)
        known=want is not None
        a,b=rs['stock'],rs['scoped']
        assert known==a['known']==b['known']
        for name,x in rs.items():
            c=arms[name];c['probes']+=1;c['ticks']+=x['ticks']
            c['eventful_positions']+=sum(x['eventful']);c['exact_owner_restores']+=x['owner_restore_exact']
            c['native_apical_cues']+=sum(t['ca3_cue_available']for t in x['apical'])
            if known:
                c['known_probes']+=1
                exact=x['decisions']==want and x['finish']=='learned_eos'
                c['known_exact']+=exact
                c['known_first_target']+=bool(x['decisions']and x['decisions'][0]==want[0])
                c['known_premature_eos']+=bool(x['decisions']==[50256] and len(want)>1 and x['finish']=='learned_eos')
                c['known_eventless_terminal']+=x['finish']=='no_mesh_event'
                c['known_eventful_first']+=bool(x['eventful']and x['eventful'][0])
                c['known_one_pole']+=x['pole_count']==1
                c['known_two_poles']+=x['pole_count']==2
            else:
                c['unsupported_probes']+=1
                c['unsupported_content_emissions']+=any(t!=50256 for t in x['decisions'])
        if known:
            counts['known_scoped_probes']+=1
            counts['known_q_changed']+=a['q_sha']!=b['q_sha']
            counts['known_pole_list_changed']+=a['poles']!=b['poles']
            counts['known_first_decoder_q_changed']+=bool(a['decoder_sha']and b['decoder_sha']and a['decoder_sha'][0]!=b['decoder_sha'][0])
            counts['known_first_full_score_changed']+=bool(a['score_shas']and b['score_shas']and a['score_shas'][0]!=b['score_shas'][0])
            counts['known_full_scores_changed']+=a['score_shas']!=b['score_shas']
            counts['known_physical_path_changed']+=a['physical_sha']!=b['physical_sha']
            counts['known_output_changed']+=a['decisions']!=b['decisions']or a['finish']!=b['finish']
            counts['known_eventless_recovered_only']+=a['finish']=='no_mesh_event' and b['finish']=='learned_eos' and b['decisions']!=want
            ax=a['decisions']==want and a['finish']=='learned_eos';bx=b['decisions']==want and b['finish']=='learned_eos'
            counts['old_exact_retained']+=ax and bx;counts['old_exact_lost']+=ax and not bx;counts['new_exact']+=not ax and bx
            assert b['scoped_calls']
        else:
            counts['unsupported_stock_exact']+=a['score_shas']==b['score_shas'] and a['physical_sha']==b['physical_sha'] and a['decisions']==b['decisions']
        groups[str(ix)]=dict(known=known,stock_finish=a['finish'],scoped_finish=b['finish'],stock_selected_count=len(a['decisions']),scoped_selected_count=len(b['decisions']),same_score=a['score_shas']==b['score_shas'],same_output=a['decisions']==b['decisions'] and a['finish']==b['finish'],same_physical=a['physical_sha']==b['physical_sha'])
    for i in (range(18,27) if retention else (0,3,6,1,4,7)):
        a,b=probes[str(i)],probes[str(i+9)]
        for name in arms:
            ct=arms[name];x,y=a[name],b[name];ct['reverse_pairs']+=1
            ct['reverse_prepared_distinct']+=x['q_sha']!=y['q_sha']
            ct['reverse_poles_distinct']+=x['poles']!=y['poles']
            ct['reverse_decoder_q_distinct']+=bool(x['decoder_sha']and y['decoder_sha']and x['decoder_sha'][0]!=y['decoder_sha'][0])
            ct['reverse_full_score_distinct']+=bool(x['score_shas']and y['score_shas']and x['score_shas'][0]!=y['score_shas'][0])
            ct['reverse_first_selected_distinct']+=bool(x['decisions']and y['decisions']and x['decisions'][0]!=y['decisions'][0])
    return dict(status='COMPLETE_COMPONENT_TRIAL',panel='retention' if retention else 'first_source_pair_and_negatives',counts=dict(counts),arms={k:dict(v)for k,v in arms.items()},groups=groups,
                total_ticks=sum(x['ticks']for x in arms.values()),owner_sha=l['owner_sha'],W_sha=l['W_sha'])
if __name__=='__main__':
    r=summarize(*sys.argv[1:3]);Path(sys.argv[3]).write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n');print({k:v for k,v in r.items()if k!='groups'})
