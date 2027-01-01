"""Independent archived BPE, source-status, native strict-output and fork verifier.

A control-only in-flight audit is explicitly not a terminal result. Physical
source/trace nonmutation was asserted by the original runtime before each
negative receipt; the archive carries its receipt, not full owner snapshots.
"""
import argparse,hashlib,json
from pathlib import Path
import torch
import panel as rp
from native_flat_scope import require,t_sha
from shared_pins import PINNED
from native_context_map import atom
from relation_acquisition import A,AH,B,BH,EOS
from epistemic_panel import expand
from native_epistemic_fork import C
from bpe_input import BPECodec
from verify_native_map import inspect_query

def verify(path,assets,control_only=False):
    raw=path.read_bytes();x=json.loads(raw)
    require(x['source_pins']==PINNED and not x.get('failure'),'source-pinned nonfailed native report')
    if not control_only:
        require(x['status']=='complete' and x['root_restored'] and tuple(x['arms'])==('identity_context','epistemic'),'terminal exact two-arm root')
    panel={q.source_id:q for q in expand(rp.source_panel)}
    truth=rp.teacher_inventory(tuple(panel.values()),rp.observed_facts())
    nt=tuple(q.source_id for q in panel.values() if q.split=='negative_train')
    nh=tuple(q.source_id for q in panel.values() if q.split in ('negative','negative_held') and q.operation=='partner')
    known=A+AH+B+BH;qualified=known+C
    require(all(tuple(x[k])==v for k,v in (('A',A),('AH',AH),('B',B),('BH',BH),('C',C),('negative_train',nt),('negative_held',nh))) and len(nt)==10 and len(nh)==8,'exact frozen source split')
    require((x['a_waves'],x['b_waves'],x['negative_waves'])==(6,3,2),'frozen schedule')
    codec=BPECodec(assets);sids=qualified+nt+nh
    source={s:codec.tokens(panel[s].raw)[0]for s in sids}
    expected={s:truth[s]['response']if s in qualified else 'unknown' for s in sids}
    target={s:codec.tokens(expected[s].encode())[0]for s in sids}
    require(all(len(target[s])==1 and target[s][0]not in source[s] and expected[s].encode()not in panel[s].raw for s in sids),'teacher absent from actual observed BPE')
    stats=dict(score_rows=0,feature_receipts=0,physical_frame_ticks=0,query_receipts=0,source_bpe_receipts=0)
    def preparation(s,row):
        require(row['preparation'] and tuple(row['preparation'][0]['actual_source_ids'])==source[s] and row['preparation'][0]['source_policy']=='source_only','independent actual BPE/source policy')
        stats['source_bpe_receipts']+=1
    def queries(panel_rows,order):
        require(tuple(panel_rows)==order,'fixed evaluation panel order')
        for s,q in panel_rows.items():
            preparation(s,q)
            require(q['expected']==expected[s] and tuple(q['expected_ids'])==target[s]+(EOS,),'independent teacher and native EOS inventory')
            _,f,c,t=inspect_query(q);stats['score_rows']+=c;stats['feature_receipts']+=f;stats['physical_frame_ticks']+=t;stats['query_receipts']+=1
        return dict(known=sum(panel_rows[s]['correct']for s in known if s in panel_rows),qualified_untrained_C=sum(panel_rows[s]['correct']for s in C if s in panel_rows),negative_train=sum(panel_rows[s]['correct']for s in nt if s in panel_rows),negative_held=sum(panel_rows[s]['correct']for s in nh if s in panel_rows))
    def teacher(s,l,negative):
        preparation(s,l);status=l['native_status']
        require(tuple(status['requested_modules'])==(('spiking',)if negative else ('dendritic','spiking')),'physical module scope')
        credit=l['credit'];require(tuple(c['target']for c in credit)==target[s]+(EOS,),'actual content and EOS credit positions')
        if negative:
            require(l['source_side_unchanged'] is True and not l['writes'] and status['dendritic_bank_updates']==0 and status['dendritic_target_positions']==0,'no semantic writer in negative teacher receipt')
        else:
            require(len(l['writes'])==1 and l['preparation'][0]['bound'],'current source teacher write receipt')
            require(tuple(l['writes'][0]['native_response_content'])==target[s],'real known native teacher response')
    def aggregate(ls):
        return dict(lessons=len(ls),teacher_ticks=sum(l['ticks']for l in ls),scored_updates=sum(c['local'] is not None for l in ls for c in l['credit']),applied_norm_sum=sum(c['local']['applied_norm']for l in ls for c in l['credit']if c['local']is not None))
    common=x['known_lessons'];require([(l['phase'],l['wave'],l['sid'])for l in common]==[(phase,w,s)for phase,ss,limit in (('A',A,6),('B',B,3))for w in range(1,limit+1)for s in ss],'complete actual known schedule')
    for l in common:teacher(l['sid'],l,False)
    require(tuple(x['known_evaluations'])==('0','A6','B3'),'fixed known checkpoints')
    base={k:queries(v,qualified+nh)for k,v in x['known_evaluations'].items()}
    report=dict(status='control_only_in_progress'if control_only else 'complete',source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],known_training=aggregate(common),known_eval=base,arms={})
    expected_mask=t_sha(atom(516,'epistemic-source-availability','unqualified').to(torch.float32))
    for mode in (('identity_context',)if control_only else ('identity_context','epistemic')):
        a=x['arms'][mode]
        require(a['root']==a['fork_restored']==x['fork_root'] and a['known_pre_exact'] is True,'exact source/physical fork before and after arm')
        ls=a['lessons'];require([(l['wave'],l['sid'])for l in ls]==[(w,s)for w in (1,2)for s in nt],'complete negative source order')
        for l in ls:teacher(l['sid'],l,True)
        queries(a['negative_zero'],nh)
        require(tuple(a['evaluations'])==('N1','N2'),'fixed negative checkpoints')
        evals={k:queries(v,qualified+nt+nh)for k,v in a['evaluations'].items()}
        final=a['evaluations']['N2'];prior=[s for s in known if x['known_evaluations']['B3'][s]['correct']]
        outcome=dict(known_previous=len(prior),known_retained=sum(final[s]['correct']for s in prior),known_all=evals['N2']['known'],qualified_untrained_C=evals['N2']['qualified_untrained_C'],negative_train=evals['N2']['negative_train'],negative_held=evals['N2']['negative_held'])
        require(outcome==a['outcome'],'independent final outcome')
        receipts=a['map_receipts']
        for s in qualified:
            r=receipts[s];require(r['status']=='QUALIFIED' and r['qualified']>0 and not r['unqualified'] and r['mask_sha']==x['known_map_receipts'][s]['mask_sha'] and not r['epistemic_axis'],'known source retained original mask')
        for s in nt+nh:
            r=receipts[s];require(r['status'] in ('UNQUALIFIED_SOURCE','CONFLICT','UNKNOWN') and r['unqualified']>0 and not r['qualified'],'actual supplied evidence status')
            if mode=='epistemic':
                require(r['mask_sha']==expected_mask and r['epistemic_axis'] is True,'one fixed evidence namespace, no target input')
            else:
                require(not r.get('epistemic_axis',False),'control has no epistemic axis')
        report['arms'][mode]=dict(training=aggregate(ls),evaluations=evals,outcome=outcome,source_status_counts={v:sum(receipts[s]['status']==v for s in nt+nh)for v in ('UNQUALIFIED_SOURCE','CONFLICT','UNKNOWN')})
    report['receipt_counts']=stats
    if not control_only:report['teacher_ticks_matched']=[l['ticks']for l in x['arms']['identity_context']['lessons']]==[l['ticks']for l in x['arms']['epistemic']['lessons']]
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--control-only',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);a.out.write_text(json.dumps(verify(a.source,a.assets,a.control_only),indent=2)+'\n')
