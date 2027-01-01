"""Independent actual score-space choice from archived exact physical credit and initial source."""
import json,sys,hashlib
from pathlib import Path
import panel as rp
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from native_flat_scope import require,t_sha
from source_alignment_fork import select_score,winner_gap_shadow
from verify_source_alignment_fork import run as verify_raw
from receipt_serialization import equal
def reconstruct(x,archive,manifest,assets):
    m=json.loads(manifest.read_text());require(x['seed']==m['seed'],'exact source seed')
    e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);bundle,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
    try:w=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
    finally:bundle.close()
    a=x['B_arms']['train_gate_zero'];steps=replay(w,x['A_lessons']);b1=replay(w,[l for l in a['lessons']if l['wave']==1]);p=t_sha(w)
    require(a['observed_score_crossover']['B1_W_pins']==a['observed_score_crossover']['B3_W_pins']=={'all':p},'actual frozen shared projector exact')
    b3=replay(w,[l for l in a['lessons']if l['wave']>1]);require(t_sha(w)==p,'actual later zero-dose W exact')
    return w,dict(common_A_updates=len(steps),B1_updates=len(b1),later_records=len(b3),W_sha=p)
def run(path,archive,manifest,assets):
    raw=path.read_bytes();x=json.loads(raw);old=verify_raw(path);require(old['status']=='complete','complete raw alignment')
    a=x['B_arms']['train_gate_zero'];p=a['alignment_probe'];s=p['score_space'];require(s['status']=='complete'and s['root_restored'],'complete actual exact score-space alignment')
    W,pins=reconstruct(x,archive,manifest,assets);require(s['projector_sha']==pins['W_sha'],'exact selection W')
    truth={q.source_id:q for q in rp.source_panel()};groups={sid:truth[sid].key+(truth[sid].context.literal,truth[sid].operation)for sid in x['A']};table={}
    for dose,v in p['candidates'].items():
      r={z['source']:z for z in v['prep']};require(set(r)==set(v['evaluations'])==set(x['A']),'strict TRAIN candidate source scope')
      table[int(dose)]={sid:{**z['rows'][0],'qualified':r[sid]['qualified']}for sid,z in v['evaluations'].items()}
    reference={sid:a['evaluations']['B1'][sid]['rows'][0]for sid in x['A']};choice,detail=select_score(reference,table,groups,W)
    require(equal(detail,s['choice']),'independent reconstructed actual score decision')
    shadow=winner_gap_shadow(reference,table,groups,W,choice);require(s['shadow_no_selection'] and equal(shadow,s['winner_gap_shadow']),'independent label-free winner-gap shadow')
    result={}
    for mode,z in s['results'].items():
      require(set(z['evaluations'])==set(x['A']+x['AH']+x['B']+x['BH']),'complete fixed actual panel')
      for r in z['prep']:
        q=truth[r['source']];k=q.key+(q.context.literal,q.operation)
        require(r['dose']==choice.get(k,0) and (r['dose']==0 or r['qualified']),'exact score-selected source dose')
      old_n=sum(z['evaluations'][sid]['correct']for sid in x['A']+x['AH']);new_n=sum(z['evaluations'][sid]['correct']for sid in x['B']+x['BH'])
      require((old_n,new_n)==(z['old_correct'],z['new_correct']),'independent strict old/new result')
      result[mode]=dict(old=old_n,new=new_n,actual_ticks=z['actual_ticks'],extra_prep=sum(r['dose']for r in z['prep']))
    require(result['cue']['extra_prep']==result['sham']['extra_prep'],'matched score cue/sham physical dose')
    require(s['negative']['original_exact'] and equal(s['negative']['evaluations'],a['negative'])and all(z['dose']==0 and not z['qualified']for z in s['negative']['prep']),'unknown exact original')
    if s['identical_choice']:require(s['reused_exact_matching_observation']and equal(s['results'],p['results']),'no duplicate when same chosen doses')
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),reconstructed=pins,choice=detail,raw=old,score=result,identical_choice=s['identical_choice'],no_held_fit=True,winner_gap_shadow=shadow,shadow_no_selection=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),*map(Path,sys.argv[3:])),indent=2)+'\n')
