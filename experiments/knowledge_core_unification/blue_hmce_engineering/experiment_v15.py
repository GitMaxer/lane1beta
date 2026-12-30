"""Deterministic source inventory fixture receipts; no actual native owner."""
import collections,json,platform,sys
from pathlib import Path
from test_source_admission_v15 import T,Bank,basis
from test_native_read_v11 import Mini,Fixture,REPO,ASSETS
from source_admission_v15 import *
from g12_source_panel import inventory,category,key

def run():
    f=Fixture(REPO,ASSETS/'data/gpt2');ss=inventory('A')+inventory('B');reg=Registry(ss);out=[]
    for s in ss:
        foreign=next(x for x in ss if key(x)!=key(s)and x.split=='train');cm={}
        for arm in ARMS:
            core=Mini(f);core.dendritic_plateau_readout=Bank([basis(0)]);w=witness(core,s)
            stock=core.clause_content_ids(list(w.bpe.token_ids));c=Contract(reg,Policy(arm),fixture=True)
            with c.scope(core,s,[{key(foreign)}],training=s.split=='train')as t:
                ids=t.plan_filter(stock);q=core.compute_stimulus_vec64(list(ids));sdr=core.dendritic_plateau_readout._compute_cortical_sdr2048(list(ids))
                t.delivered(ids,ids,q,sdr);prepared,row=t.cleanup();t.prepared(prepared,row)
                r=dict(source=s.source_id,raw=s.prompt,source_sha=s.digest,split=s.split,category=category(s),facet=s.phase,arm=arm,status=t.status,source_admitted=t.source_admitted,
                       token_count=len(w.bpe.token_ids),protected_sites=t.plan['protected'],literal_spans=w.spans,literal_bpe_sites=w.sites,ids=tuple(w.bpe.token_ids),bpe_sha=w.bpe.digest,
                       q_sha=tsha(prepared),row=row,log=t.log,native_active=False,actual_owner=False)
                cm[arm]=r;out.append(r)
        for arm in ('keyed','preserve','cue','composed','composed_cue_sham','composed_deranged'):
            if category(s) in ('new_partner','unknown_ref'):
                assert cm[arm]['q_sha']==cm['stock']['q_sha'] and cm[arm]['row']==cm['stock']['row']
        a,b=cm['composed'],cm['composed_deranged']
        if a['source_admitted']and b['source_admitted']:
            x=next(z for z in a['log']if z['stage']=='precleanup_cue');y=next(z for z in b['log']if z['stage']=='precleanup_cue')
            assert abs(x['angle']-y['angle'])<2e-6 and abs(x['after_norm']-y['after_norm'])<2e-6
            assert a['log'][1]==b['log'][1]
            h=cm['composed_cue_sham'];assert h['log'][1]==a['log'][1] and h['log'][0]['route']==a['log'][0]['route'] and next(z for z in h['log']if z['stage']=='precleanup_cue')['actual_sha']==y['actual_sha']
    summary={}
    for arm in ARMS:
        rows=[r for r in out if r['arm']==arm]
        summary[arm]=dict(n=len(rows),statuses=dict(collections.Counter(r['status']for r in rows)),source_admitted=sum(r['source_admitted']for r in rows),
          exact_source_site_complete=sum(r['log'][1]['complete']for r in rows),transported=sum(next(z for z in r['log']if z['stage']=='precleanup_cue')['angle']>0 for r in rows),
          foreign_row_selected=sum(r['row']==0 for r in rows),known_source_foreign_row_selected=sum(r['row']==0 and r['source_admitted']for r in rows),
          actual_native_physical_receipts=0)
    result=dict(scope='isolated fixture, actual pinned Flat sensor math/BPE and ReadoutMath with synthetic vectors; no native owner, no learning/expressive efficacy',source_inventory=len(ss),train=sum(s.split=='train'for s in ss),held=sum(s.split!='train'for s in ss),
      all_rows=len(out),controls_same_angle_norm_filter=sum(r['arm']=='composed'and r['source_admitted']for r in out),summaries=summary,python=sys.version,torch=torch.__version__,numpy=np.__version__,os=platform.platform(),cpu_threads=torch.get_num_threads())
    return out,result
if __name__=='__main__':
    root=Path(__file__).with_name('results_v15');rows,result=run()
    (root/'fixture_receipts.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n'for r in rows));(root/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,indent=2,sort_keys=True))
