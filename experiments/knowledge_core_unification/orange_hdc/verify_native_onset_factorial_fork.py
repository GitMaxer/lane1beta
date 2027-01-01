"""Recompute archived strict natural output/teacher/source/root contracts per arm."""
import argparse,hashlib,json
from pathlib import Path
import panel as rp
from native_flat_scope import require
from shared_pins import PINNED
from native_onset_kernel_contrast import FACTORIAL_MODES
from relation_acquisition import A,AH,B,BH,EOS
from verify_native_map import inspect_query
from bpe_input import BPECodec
def verify(path,assets):
    raw=path.read_bytes();x=json.loads(raw)
    require(x['status']=='complete' and x['root_restored'] and x['seed']==22217 and tuple(x['modes'])==FACTORIAL_MODES and tuple(x['arms'])==FACTORIAL_MODES,'terminal fixed factor order and exact outer root')
    require(x['source_pins']==PINNED and x['waves']==2 and x['b_waves']==3 and all(tuple(x[k])==v for k,v in (('A',A),('AH',AH),('B',B),('BH',BH))),'fixed source split and lesson schedule')
    panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(tuple(panel.values()),rp.observed_facts());known=A+AH+B+BH;neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner')
    codec=BPECodec(assets);source={s:codec.tokens(panel[s].raw)[0]for s in known+neg};expected={s:truth[s]['response']if s in known else 'unknown'for s in known+neg};target={s:codec.tokens(expected[s].encode())[0]for s in known+neg}
    require(all(len(target[s])==1 and target[s][0]not in source[s]and expected[s].encode()not in panel[s].raw for s in known+neg),'teacher absent from actual observed source')
    totals=dict(queries=0,feature_receipts=0,score_rows=0,physical_frame_ticks=0,source_bpe_receipts=0)
    def preparation(s,row):
        require(row['preparation'] and tuple(row['preparation'][0]['actual_source_ids'])==source[s]and row['preparation'][0]['source_policy']=='source_only','current actual source BPE receipt');totals['source_bpe_receipts']+=1
    def queries(v,order):
        require(tuple(v)==order,'fixed actual query order')
        for s,q in v.items():
            preparation(s,q);require(q['expected']==expected[s] and tuple(q['expected_ids'])==target[s]+(EOS,),'independent teacher and EOS inventory')
            _,f,c,t=inspect_query(q);totals['queries']+=1;totals['feature_receipts']+=f;totals['score_rows']+=c;totals['physical_frame_ticks']+=t
        return dict(A=sum(v[s]['correct']for s in A+AH if s in v),B=sum(v[s]['correct']for s in B+BH if s in v),A_held=sum(v[s]['correct']for s in AH if s in v),B_held=sum(v[s]['correct']for s in BH if s in v),negative=sum(v[s]['correct']for s in neg if s in v),ticks=sum(z['ticks']for z in v.values()))
    expected_schedule=[(ph,w,s)for ph,ss,n in (('A',A,2),('B',B,3))for w in range(1,n+1)for s in ss]
    out={}
    for mode,a in x['arms'].items():
        require(a['status']=='complete'and a['root_restored']and a['initial_root_sha']==x['root_sha']and a['B_root_restored']==a['B_root']and a['A_pre_exact'],'exact per-arm initial, anchored read and common A restore')
        ls=a['lessons'];require([(l['phase'],l['wave'],l['sid'])for l in ls]==expected_schedule,'actual same-source training schedule')
        for l in ls:
            s=l['sid'];preparation(s,l);require(len(l['writes'])==1 and l['preparation'][0]['bound'] and tuple(l['writes'][0]['native_response_content'])==target[s] and tuple(c['target']for c in l['credit'])==target[s]+(EOS,),'physical current teacher write and credit')
        require(tuple(a['evaluations'])==('0','A2','B1','B3'),'fixed full panel checkpoints')
        evals={n:queries(v,known)for n,v in a['evaluations'].items()};queries(a['B_zero'],B+BH);negative=queries(a['negative'],neg)
        prior=[s for s in A+AH if a['evaluations']['A2'][s]['correct']];final=a['evaluations']['B3'];outcome=dict(A_previous=len(prior),A_retained=sum(final[s]['correct']for s in prior),A_all=evals['B3']['A'],B_all=evals['B3']['B'])
        require(outcome==a['outcome']and a['A_gate']['full']==(len(prior)==6),'unconditional and conditional A/B outcome')
        rows=a['onset_receipts'];require(len(rows)==a['onset_counts']['onset']<=4096 and len(rows)>0,'complete observed kernel receipts')
        for r in rows:
            require(r['no_source_or_target_input']and abs(r['raw_norm']-r['applied_norm'])<1e-6 and r['abs_of_signed']==r['unsigned_transition']and r['abs_of_signed_square']==r['raw_transition'],'actual factorial same magnitude identities')
            field={'raw_square':'raw_transition','absolute_linear':'unsigned_transition','signed_linear':'signed_transition','signed_square':'signed_square'}[mode]
            require(r['applied']==r[field]and r['raw_returned']==(mode=='raw_square'),'actual native selected parity/power')
        def metric(phase):
            q=[l for l in ls if l['phase']==phase];return dict(teachers=len(q),ticks=sum(l['ticks']for l in q),scored=sum(c['local']is not None for l in q for c in l['credit']),norm=sum(c['local']['applied_norm']for l in q for c in l['credit']if c['local']is not None))
        out[mode]=dict(A=metric('A'),B=metric('B'),evaluations=evals,outcome=outcome,negative=negative,onset_receipts=len(rows))
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),seed=x['seed'],arms=out,teacher_ticks_matched=len({tuple(l['ticks']for l in a['lessons'])for a in x['arms'].values()})==1,receipt_counts=totals,negative_count=len(neg))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--assets',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(verify(a.source,a.assets),indent=2)+'\n')
