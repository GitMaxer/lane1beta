"""Independent Blue03M assignment receipt chronology gate; research only.
Run after exact upstream audit. No native owner, no output/authority changes."""
from collections import Counter
import json
from pathlib import Path
import gzip

def need(ok,msg):
    if not ok: raise ValueError(msg)
def geometry(rec,mode,expected_phase,case,legacy_baseline=False):
    g=rec.get('geometry')
    if g is None:return False
    need(rec.get('source')==case['key'],'geometry source occurrence')
    want=('swapped','train') if mode=='assignment_swap' and expected_phase=='train' else ('true','eval') if mode=='assignment_swap' else ('true','fixed')
    # Legacy seed3079 records predate the optional assignment/phase metadata.
    legacy_missing=legacy_baseline and mode in ('scope_only','event_geometry') and not ({'assignment','phase'} & g.keys())
    need(legacy_missing or (g.get('assignment'),g.get('phase'))==want,'assignment must match independently observed actual stage')
    need(g.get('binding')==('event_geometry' if mode=='assignment_swap' else mode),'fixed geometry binding')
    need(g.get('mixed_q')==rec.get('actual_q_sha') and isinstance(g.get('mixed_q'),str) and len(g['mixed_q'])==64,'actual transformed query hash join')
    ids=tuple(case['prompt_ids']);ctx=tuple(g.get('context_ids',()))
    need(tuple(g.get('source_ids',()))==ids and ctx and any(ids[i:i+len(ctx)]==ctx for i in range(len(ids)-len(ctx)+1)),'ordered actual source token span')
    return True

def check(rows,mode,seed=3191):
    need(mode in ('scope_only','event_geometry','assignment_swap') and type(seed)is int,'prospective mode/seed')
    it=iter(rows);start=next(it,None)
    need(type(start)is dict and start.get('stage')=='start' and start.get('mode')==mode and start.get('seed')==seed,'exact initial cohort')
    cases={row['key']:row for row in start['cases']}
    need(len(cases)==51 and Counter(c['split'] for c in cases.values())=={'train':32,'heldout':16,'negative':3},'complete case inventory')
    legacy_baseline=seed==3079 and mode in ('scope_only','event_geometry')
    wave=0;active=None;seen=set();train_counts=[];observed=set();anchor=False;counts=Counter();terminal=False;panel_keys=set();cleanup_records=set()
    for i,r in enumerate(it):
        need(i<10000 and type(r)is dict and not terminal,'bounded terminal chronology')
        st=r.get('stage')
        if st=='initial_anchor':
            need(not anchor and wave==0 and active is None and counts['stock-initial']==16,'initial-only anchor')
            anchor=True
        elif st=='wave_begin':
            need(anchor and wave<3 and active is None and r.get('wave')==wave+1 and not counts['post-A'],'ordered native training wave')
            wave+=1;active=wave;seen=set();cleanup_records=set()
        elif st=='scoped_cleanup':
            need(active is not None and r.get('source') in cases and cases[r['source']]['split']=='train','top-level cleanup outside authenticated wave')
            if geometry(r,mode,'train',cases[r['source']],legacy_baseline):
                pin=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)
                need(pin not in cleanup_records,'duplicate cleanup record in training wave')
                cleanup_records.add(pin);seen.add(r['source']);counts['train_geometry']+=1
        elif st=='training':
            need(active==wave and r.get('wave')==wave,'native wave completion')
            lesson=r.get('lessons',[]);need(len(lesson)==len(set(lesson))==32 and all(k in cases and cases[k]['split']=='train' for k in lesson),'actual training keys')
            need(seen==set(lesson),'at least one actually declared geometry receipt for every completed teaching source')
            need(r.get('physical_ticks')==320,'actual wave budget')
            train_counts.append(len(seen));observed.update(seen);active=None
        elif st=='panel':
            tag=r.get('tag');key=r.get('key')
            need(active is None and key in cases and (tag,key) not in panel_keys,'independent panel source/stage')
            panel_keys.add((tag,key))
            if tag=='stock-initial':
                need(wave==0 and not anchor and cases[key]['split']=='heldout','pretrain held panel')
                need(not any(x.get('geometry') is not None for x in r.get('scoped',())),'initial stock must be untransformed')
            else:
                need(wave==3 and len(train_counts)==3 and tag in ('post-A','negative','context-revoked'),'post-train panel chronology')
                need((tag=='post-A' and cases[key]['split']!='negative') or (tag=='negative' and cases[key]['split']=='negative') or (tag=='context-revoked' and cases[key]['split']=='heldout'),'panel split')
                gsum=0;cleanup_records=set()
                for x in r.get('scoped',()):
                    if x.get('stage')=='scoped_cleanup':
                        if geometry(x,mode,'eval',cases[key],legacy_baseline):
                            pin=json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
                            need(pin not in cleanup_records,'duplicate cleanup record in evaluation panel')
                            cleanup_records.add(pin);gsum+=1
                if tag in ('negative','context-revoked'):
                    need(gsum==0,'unqualified or revoked source geometry')
                else:
                    need(gsum>0,'missing known post-A panel geometry')
                    counts['post_with_geometry']+=1
                counts['eval_geometry']+=gsum
            counts[tag]+=1
        elif st=='terminal':
            need(active is None and wave==3 and r.get('status')=='COMPLETE' and r.get('mode')==mode and r.get('seed')==seed and r.get('clock')==960,'terminal identity and actual clock')
            terminal=True
        # Other actual native writer/read receipts independently validated by audit.py.
    need(terminal and anchor and len(observed)==32 and train_counts==[32,32,32],'complete fixed wave chronology')
    need({k:counts[k] for k in ('stock-initial','post-A','negative','context-revoked')}=={'stock-initial':16,'post-A':48,'negative':3,'context-revoked':1},'complete held and negative denominator')
    return dict(status='CHRONOLOGY_PASS',mode=mode,seed=seed,counts=dict(counts),train_geometry_sources=train_counts,all_known_post_geometry=counts['post_with_geometry']==48,execution_permitted=False)
def compare(audits,chronologies):
    modes=('scope_only','event_geometry','assignment_swap')
    need(set(audits)==set(chronologies)==set(modes),'all predeclared arms are mandatory')
    need(all(audits[m]['status']=='COMPLETE' and chronologies[m]['status']=='CHRONOLOGY_PASS' for m in modes),'no partial-arm promotion')
    need(len({audits[m]['anchor'] for m in modes})==1 and all(audits[m]['train_ticks']==960 and audits[m]['teacher_positions']==192 for m in modes),'exact shared pristine and native lesson budget')
    need(len({chronologies[m]['seed'] for m in modes})==1 and all(chronologies[m]['mode']==m and chronologies[m]['all_known_post_geometry'] for m in modes),'exact same cohort and all known geometry')
    # Separate mechanical selection availability from final behavioral score.
    availability={m:tuple(tuple(audits[m]['results'][s][k]for k in ('count','first_eventful','authority','unique_trace'))for s in ('train','heldout'))for m in modes}
    equal=all(v==((32,32,32,32),(16,16,16,16))for v in availability.values())
    held={m:audits[m]['results']['heldout']['joint_location_pairs'] for m in modes}
    updates={m:audits[m]['scored_updates']for m in modes}
    eval_ticks={m:audits[m]['eval_ticks']for m in modes}
    accepted=equal and held['event_geometry']>=7 and held['event_geometry']>max(held['scope_only'],held['assignment_swap'])
    return dict(status='PANEL_SIGNAL' if accepted else 'NOT_QUALIFIED',held_pairs=held,equal_complete_availability=equal,scored_updates=updates,equal_scored_updates=len(set(updates.values()))==1,eval_ticks=eval_ticks,equal_eval_ticks=len(set(eval_ticks.values()))==1,execution_permitted=False)
def main():
    import argparse
    import audit as upstream
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    modes=('scope_only','event_geometry','assignment_swap');audits={};chronologies={}
    for mode in modes:
        paths=[a.directory/(mode+'.jsonl.gz'),a.directory/(mode+'.jsonl')]
        candidate=next((x for x in paths if x.is_file()),None)
        need(candidate is not None,'missing predeclared arm')
        audits[mode]=upstream.audit(candidate,mode,a.seed)
        need(audits[mode]['status']=='COMPLETE','complete arm required before comparison')
        chronologies[mode]=audits[mode]['geometry_chronology']
    print(json.dumps(compare(audits,chronologies),sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
