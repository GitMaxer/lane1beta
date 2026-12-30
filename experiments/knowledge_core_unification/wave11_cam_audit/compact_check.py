"""Cross-check compact donor receipts; never raw owner replay."""
from pathlib import Path
import json,sys
D=Path(sys.argv[1]);Y=D/'experiments/knowledge_core_unification/yellow'
def read(p):return json.loads(p.read_bytes())
def audits(y,pattern):return {a['arm']:a for a in map(read,(Y/f'y{y}/evidence').glob(pattern))}
A=audits(47,'3793-*.audit.json');Q={a['arm']:a for a in read(Y/'y58/results_3793.json')};Z={a['arm']:a for a in read(Y/'y60/results_3793.json')};J={a['arm']:a for a in read(Y/'y47/evidence/credit_joins_3793.json')}
assert set(A)==set(Q)==set(Z)==set(J)=={'stock','gain25','gain0'}
assert len({a['initial_owner']for a in A.values()})==1 and all(a['training_ticks']==1080 for a in A.values())
base=set(Z['stock']['correct']);parts={}
for arm,a in A.items():
 q,z,j=Q[arm],Z[arm],J[arm];m=a['metrics']
 assert a['raw_sha256']==q['raw_sha256']==z['raw_sha256'] and a['seed']==q['seed']==z['seed']==j['seed']==3793
 assert m['all']==m['old']+m['new']==len(set(z['correct'])) and m['eventful']==m['learned_EOS']==36
 assert len(base&set(z['correct']))==z['stock_correct_retained'] and len(set(z['correct'])-base)==z['new_correct']
 n=z['negative'];assert len(n)==6 and all(not v['authority']for v in n.values());assert sum(v['blank_eos']for v in n.values())==z['negative_blank_eos']
 assert q['common_positions']==184 and q['stats']['cross']['n']==477 and q['stats']['cross']['negative']==424
 assert q['actual_scored_total']==j['actual_ordered_onset_credit_joins']+j['actual_ordered_stop_credit_joins']
 parts[arm]=dict(final=m['all'],retained_stock=z['stock_correct_retained'],negative_blank=z['negative_blank_eos'],raw_sha=a['raw_sha256'])
B=audits(63,'3779-*.audit.json');assert len(B)==3 and len(set(a['initial_baseline_sha']for a in B.values()))==1
res={}
for k,a in B.items():
 assert a['training_ticks']==2520 and a['actual_rehearsals']==36 and a['actual_acquisitions']==252 and a['eventful']==72
 assert a['phases'][-1]['post_exact']==a['final_exact'] and all(z['old_after']+z['new_after']==z['post_exact'] and z['old_before']+z['new_before']==z['pre_exact']for z in a['phases'])
 for j,ids in a['selections'].items():
  assert len(ids)==len(set(ids))==12
  contexts=[int(i.split('-')[1])for i in ids];assert all(c<2*(int(j)-1)for c in contexts) and len(set(contexts))==2*(int(j)-1) and len(set(contexts.count(c)for c in contexts))==1
 res[k]=dict(final=a['final_exact'],learned_EOS=a['learned_EOS'],extra_probe_ticks=a['extra_probe_eval_ticks'],original_retained=a['original_retained'],raw_sha=a['raw_sha256'])
assert res['benefit_old']['extra_probe_ticks']==6 and sum(a['extra_probe_ticks']for a in res.values())==6
S=audits(64,'3847-*.audit.json');assert len(S)==2 and len({a['initial_owner']for a in S.values()})==1 and all(a['training_ticks']==2160 and a['metrics']==a['phases'][-1] and a['metrics']['old']+a['metrics']['new']==a['metrics']['exact']for a in S.values())
G=audits(66,'3781-*.audit.json');assert len(G)==2 and all(a['training_ticks']==1080 and a['actual_rowless_writer_rechecks']==108 and a['actual_reader_rechecks']==270 for a in G.values())
out=dict(scope='compact donor receipt internal consistency, not independent raw owner replay',Y47_3793=parts,Y63_3779=res,Y64_scale={k:a['metrics']for k,a in S.items()},Y66_guard={k:dict(metrics=a['metrics'],rowless_rechecks=a['actual_rowless_writer_rechecks'],raw_sha=a['raw_sha256'])for k,a in G.items()})
print(json.dumps(out,indent=2))
