"""Independent compact donor audit arithmetic/inventory checks, not raw native replay."""
import collections,json,pathlib,sys
P=pathlib.Path(sys.argv[1]);load=lambda p:json.loads((P/p).read_text());out={}
rows=[load(f'y36/evidence/{seed}-{arm}.audit.json')for seed in (3719,3733)for arm in ('benefit_old','risk_old','random_old')];summary=load('y36/summary.json')
assert sorted(rows,key=lambda x:(x['seed'],x['arm']))==sorted(summary['audits'],key=lambda x:(x['seed'],x['arm']))
for seed in (3719,3733):
 r=[x for x in rows if x['seed']==seed];assert len({x['baseline_evidence_sha']for x in r})==1 and all(x['B']==r[0]['B']and x['A_exact']==r[0]['A_exact']for x in r)
for r in rows:
 assert r['status']=='INDEPENDENT_Y36_REHEARSAL_AUDIT_PASS' and not r['execution_permitted'] and r['training_ticks']==1200 and r['actual_acquisitions']==120 and r['actual_rehearsals']==12
 assert len(set(r['chosen']))==12 and collections.Counter(s.split('-')[1]for s in r['chosen'])=={'0':6,'1':6} and all(s.startswith('train-')for s in r['chosen'])
 assert r['final']['all']==r['final']['old']+r['final']['new'] and r['final']['eventful']==r['final']['learned_EOS']==36
 assert r['final']['retained_B_old']+r['final']['old_recovered_from_B']==r['final']['old'] and r['final']['retained_B_new']+r['final']['new_recovered_from_B']==r['final']['new']
assert len({r['raw_sha256']for r in rows})==6
fields=('all','old','new','retained_B_old','retained_B_new','retained_A','old_recovered_from_B','new_recovered_from_B')
out['Y36']={arm:{key:sum(r['final'][key]for r in rows if r['arm']==arm)for key in fields}for arm in ('benefit_old','risk_old','random_old')}
assert [out['Y36'][arm]['all']for arm in ('benefit_old','risk_old','random_old')]==[51,40,37]
out['Y36']['baseline_B']=sum(r['B']['all']for r in rows if r['arm']=='benefit_old');assert out['Y36']['baseline_B']==46
out['Y36']['actual_train_ticks']=sum(r['training_ticks']for r in rows)
out['Y36']['actual_acquisitions']=sum(r['actual_acquisitions']for r in rows)
q=load('y34/evidence/3671-pair.json');assert q['early']['n']==q['early']['same_decision_ids']==q['early']['score_hash_equal']==230 and q['final_exact_frame']==q['final_exact_reuse']==0 and not q['execution_permitted'];out['Y34']=dict(early=q['early']['n'],whole_owner_equal=q['early']['equal']['owner_after'],frame_geom=q['frame_geometry'],reuse_geom=q['reuse_geometry'])
r=load('y37/evidence/3461-recovery_guarded.audit.json');q=load('y37/evidence/reference_comparison.json');assert r['actual_callbacks']==q['callbacks_exact']==4 and r['apical_updates']==8 and r['source_attribution_score_checks']==9 and r['budget']==18432 and not r['execution_permitted'];assert q['physical_block_hashes']==144
out['Y37']=dict(physical_blocks=q['physical_block_hashes'],actual_callbacks=r['actual_callbacks'],post_exact=r['post_exact'],source_checks=r['source_attribution_score_checks'])
b=load('y41/credit_blocks.json');rs=b if type(b)is list else b['runs'];assert len(rs)==9 and all(not x['execution_permitted']for x in rs)
metrics=('baseline','realized','no_population','matched_no_population');out['Y41']={mode:{k:sum(r['metrics'][mode][k]for r in rs)for k in ('positive','lost_positive','recovered')}for mode in metrics};out['Y41']['native_updates']=sum(r['actual_updates']for r in rs);assert out['Y41']['realized']['lost_positive']==56 and out['Y41']['no_population']['lost_positive']==32 and out['Y41']['native_updates']==181
m=load('y42/benchmark.json');out['Y42']=dict(previous_ratio=1-m['cohort_packed_bytes']/m['separate_v1_packed_bytes'],raw_ratio=1-m['cohort_packed_bytes']/m['original_bytes'],exact_roundtrips=m['exact_roundtrips']);assert m['exact_roundtrips']==3 and not m['execution_permitted']
out['scope']='compact donor receipt inventory and independent arithmetic only; raw split native archives NOT reconstructed here; no new native run'
pathlib.Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
