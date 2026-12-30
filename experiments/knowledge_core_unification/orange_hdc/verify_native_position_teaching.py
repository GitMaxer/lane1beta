"""Detached checks on independently observed native position teaching fork."""
import json,sys,hashlib
from pathlib import Path
from native_flat_scope import require
from verify_native_position_fork import run as verify_position
from source_position_teaching import metrics
def run(path,assets):
    raw=path.read_bytes();x=json.loads(raw);base=verify_position(path,assets);out=x['post_position_teaching'];train=x['panel'][:4];held=x['panel'][4:];extra_train=out['extra_train'];extra_held=out['extra_held'];require(out['no_held_fit']and set(out['train_only_gate'])==set(train),'train-only gate')
    if out['status']=='not_admitted':return dict(status='not_admitted',source_sha=hashlib.sha256(raw).hexdigest(),gate=out['train_only_gate'])
    require(out['status']=='complete'and out['root_restored']and sum(out['train_only_gate'].values())>=2,'complete restored source-position teacher gate')
    for s in train:
        shadow=x['arms']['cue_token_position_shadow'];should=False
        for r in shadow['position_trace']:
            if r['source']!=s or r['prefix']or r['status']!='qualified_shadow'or not r['projected_votes']:continue
            ids={i for rs in r['projected_ancestry'].values()for i in rs}
            should=should or any(m['source']==s and m['physical_tick']==r['physical_tick']and m['cue_norm']>0 and ids&set(m['provenance']['mesh_source_episode_ids'])for m in shadow['actual_mesh_recall_trace'])
        require(out['train_only_gate'][s]==should,'independent train gate evidence')
    for k,z in out['baseline'].items():require(z['metrics']==metrics(z['evaluations'],train,held,extra_train,extra_held),'exact pre teacher cohort metrics')
    a={}
    for mode,y in out['arms'].items():
        require(y['root_restored']and [l['sid']for l in y['lessons']]==train,'fixed source teacher order')
        require(all(r['status']!='qualified_position_return'for r in y['negative']['position_trace']),'negative temporal position veto')
        for z in y['results'].values():require(z['metrics']==metrics(z['evaluations'],train,held,extra_train,extra_held),'exact post teacher cohort metrics')
        a[mode]=dict(teacher_ticks=[l['ticks']for l in y['lessons']],teacher_positive=sum(z['status']=='qualified_position_return'for z in y['teacher_trace']['position_trace']),teacher_shadow=sum(z['status']=='qualified_shadow'for z in y['teacher_trace']['position_trace']),post={k:z['metrics']for k,z in y['results'].items()})
    require(out['ticks_matched']==(a['horizon']['teacher_ticks']==a['position']['teacher_ticks']),'actual matched budget indicator')
    diag=out.get('omission_diagnostic');verified_diag=None
    if diag is not None:
        panel=held+extra_held;require(diag['held_panel']==panel,'fixed held omission cohort')
        if diag['status']=='complete':
            require(diag['root_restored']and (diag['strict_selected_post']>diag['strict_selected_pre']or diag['strict_selected_post']>diag['strict_selected_control']),'conditional observed gain and exact roots')
            def first(rows):
                r={}
                for z in rows:
                    if z['source']in panel:r.setdefault(z['source'],(z['tick'],z['raw_query'],z['returned'],z['qualified']))
                return r
            original_pre=x['arms']['cue_token_position']['actual_retrieval']+out['baseline']['position']['retrieval'];original_post=out['arms']['position']['results']['position']['retrieval'];verified_diag={}
            for phase,orig in(('pre',original_pre),('post',original_post)):
                verified_diag[phase]={}
                for mode,z in diag[phase].items():
                    require(set(z['evaluations'])==set(panel)and first(z['retrieval'])==first(orig),'same actual initial recall per held source')
                    for row in z['omission_trace']:
                        require(row['source']in panel and row['mode']==mode and row['original_votes'],'actual qualified source omission')
                        require(row['returned_cue_norm']==0 if mode=='direct'else row['returned_votes']=={},'withhold only native cue')
                    verified_diag[phase][mode]=dict(correct=sum(r['correct']for r in z['evaluations'].values()),omitted_positions=len(z['omission_trace']))
        else:require(diag['status']=='not_admitted','unqualified diagnostic status')
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),base=base,gate=out['train_only_gate'],baseline={k:z['metrics']for k,z in out['baseline'].items()},arms=a,ticks_matched=out['ticks_matched'],no_held_fit=True,omission=verified_diag)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2))
