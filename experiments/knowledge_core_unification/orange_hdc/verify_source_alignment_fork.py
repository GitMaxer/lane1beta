"""Independent actual TRAIN-only dose decision and physical read comparison."""
import json,sys,hashlib
from pathlib import Path
import panel as rp
from native_flat_scope import require
from source_alignment_fork import select
from receipt_serialization import equal
def run(path):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'terminal actual frozen-W alignment fork')
    a=x['B_arms']['train_gate_zero'];p=a['alignment_probe']
    if p['status']=='not_admitted':return p
    require(p['status']=='complete'and p['root_restored']and p['no_held_fit']and p['train_only']==x['A']and a['gate_wave']==1,'complete exact TRAIN-only alignment fork')
    truth={q.source_id:q for q in rp.source_panel()};groups={s:truth[s].key+(truth[s].context.literal,truth[s].operation)for s in x['A']};table={}
    for dose,v in p['candidates'].items():
        r={z['source']:z for z in v['prep']};require(set(r)==set(v['evaluations'])==set(x['A']),'strict train-only candidate scope');table[int(dose)]={s:{**z['rows'][0],'qualified':r[s]['qualified']}for s,z in v['evaluations'].items()}
    reference={s:a['evaluations']['B1'][s]['rows'][0]for s in x['A']};choice,detail=select(reference,table,groups);require(equal(detail,p['choice']),'independent exact prior-feature geometry dose choice')
    base=a['evaluations']['B3'];require(equal(p['candidates']['0']['evaluations'],{s:base[s]for s in x['A']}),'exact original stock train baseline')
    rows={}
    for mode,z in p['results'].items():
        require(set(z['evaluations'])==set(x['A']+x['AH']+x['B']+x['BH']),'complete fixed actual panel')
        for r in z['prep']:
            q=truth[r['source']];k=q.key+(q.context.literal,q.operation)
            require(r['dose']==choice.get(k,0) and (r['dose']==0 or r['qualified']),'exact source-specific selected dose')
        old=sum(z['evaluations'][s]['correct']for s in x['A']+x['AH']);new=sum(z['evaluations'][s]['correct']for s in x['B']+x['BH']);require((old,new)==(z['old_correct'],z['new_correct']),'independent strict old/new results')
        rows[mode]=dict(old=old,new=new,actual_ticks=z['actual_ticks'],extra_prep=sum(r['dose']for r in z['prep']))
    require(rows['cue']['extra_prep']==rows['sham']['extra_prep'],'matched actual source/sham prep dose')
    require(p['negative']['original_exact'] and p['negative']['evaluations']==a['negative']and all(z['dose']==0 and not z['qualified']for z in p['negative']['prep']),'unknown actual unmodified')
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),choice=detail,baseline=dict(old=p['baseline_old'],new=p['baseline_new']),rows=rows,no_held_fit=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2)+'\n')
