"""Independent scalar checks of exact crossed results and online causal eligibility ledgers."""
import argparse,json,math,importlib.util
from pathlib import Path

def load(p):return json.loads(p.read_text())
def replay_bank(raw):
    seen={};last=-1;ix={tuple(r['key']):r for r in raw['interventions']};used=set();count=0
    for e in raw['events']:
        w,i,pos=e['key'];key=(i,pos,e['target']);assert e['tick']>last;last=e['tick']
        if e['used']:
            assert e['fresh'] and e['status']=='scored'
            if w>raw['boundary']:
                rec=ix[(w,i,pos)];actual=[x for k in sorted(seen) for x in seen[k]];assert rec['bank_keys']==actual and len(actual)<=14 and all(x['tick']<e['tick'] for x in actual)
                count+=len(actual)+1;used.add((w,i,pos))
            v=dict(wave=w,i=i,pos=pos,target=e['target'],tick=e['tick'],read_sha=e['read_sha']);a=seen.setdefault(key,[]);a.append(v);del a[:-2]
        else:assert (w,i,pos) not in ix
    assert set(ix)==used and raw['final_bank']==[x for k in sorted(seen) for x in seen[k]]
    return count

def check_cross(r,prior):
    assert r['exact_receipt'] and r['seed']==prior['seed'] and r['boundary']==prior['boundary'] and r['mode']==prior['mode']
    snapshots=prior['snapshots'];parents=[]
    for ss in snapshots:parents.append({(q['i'],q['history_index'],v['pos']):v for q in ss['queries'] if q['teacher'] for v in q['rows']})
    assert len(r['rows'])==len(parents[0])==len(parents[1]);count=0
    for row in r['rows']:
        k=(row['i'],row['history'],row['pos']);u,v=[p[k] for p in parents];assert row['target']==u['target']==v['target'] and row['fresh']==[u['fresh'],v['fresh']] and row['before_margin']==u['margin'] and row['after_margin']==v['margin']
        if all(row['fresh']):
            x=row['cross'];assert len(x)==4
            for a,b in [(x[0],u),(x[3],v)]:assert all(a[t]==b[t] for t in ('margin','rival','rank','argmax','logit_sha'))
            m=row['fixed'];assert row['fixed_rival']==v['rival'] and abs(m[3]-v['margin'])<1e-7
            assert abs((m[1]-m[0])-row['W_only'])<1e-12 and abs((m[2]-m[0])-row['read_only'])<1e-12 and abs((m[3]-m[2]-m[1]+m[0])-row['interaction'])<1e-12 and abs(row['W_only']+row['read_only']+row['interaction']-row['delta'])<1e-12
            count+=1
        else:assert 'cross' not in row
    return count

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--fixed',type=Path,required=True);p.add_argument('--stock',type=Path,required=True);p.add_argument('--cross-only',action='store_true');a=p.parse_args();rows=[];cross=[]
 spec=importlib.util.spec_from_file_location('direction_summary',a.fixed/'summary.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 for seed in (302,304):
  for mode in ('direction','sham'):
   x=load(a.dir/f'cross_{seed}_{mode}.json');prior=load(a.fixed/f'{seed}_2_{mode}.json');n=check_cross(x,prior);selected=[r for r in x['rows'] if (seed==302 and r['i']==0 and r['history']==2 and r['pos']==0) or (seed==304 and r['i']==1 and r['pos'] in (0,1,2))];lost=[r for r in x['rows'] if all(r['fresh']) and r['before_margin']>0 and r['after_margin']<=0];joint=sum(all(q['margin']>0 for q in r['cross'][:3]) for r in lost);cross.append(dict(seed=seed,mode=mode,physical_pairs=n,lost=len(lost),joint_only_lost=joint,ticks=x['physical_ticks'],SLL=x['SLL'],selected=selected))
 result=dict(cross=cross,cross_physical_pairs=sum(x['physical_pairs'] for x in cross),cross_ticks=sum(x['ticks'] for x in cross),cross_SLL=sum(x['SLL'] for x in cross),lost_teacher_positions=sum(x['lost'] for x in cross),joint_only_lost=sum(x['joint_only_lost'] for x in cross))
 if not a.cross_only:
  for seed in (302,304):
   for b in (2,8):
    x=load(a.stock/f'{seed}_{b}_70.json');fixed=load(a.fixed/f'{seed}_{b}_direction.json');d=load(a.dir/f'{seed}_{b}_direction.json');s=load(a.dir/f'{seed}_{b}_sham.json');nd=replay_bank(d);ns=replay_bank(s);r=mod.compare(x,d,s);assert mod.same_pre(fixed,d);r.update(fixed_direction=mod.outcome(fixed),bank_direction_rows=nd,bank_sham_rows=ns,prior_retained_fixed=sum(old and new for old,new in zip(r['before']['free'],mod.outcome(fixed)['free'])));rows.append(r)
  result.update(rows=rows,online_ticks=sum(x['ticks'] for x in rows),online_SLL=sum(x['SLL'] for x in rows),arms={k:dict(free=sum(sum(r[k]['free_by_case']) for r in rows),teacher_correct=sum(r[k]['teacher_correct'] for r in rows),teacher_physical=sum(r[k]['teacher_physical'] for r in rows),mixed_positive=sum(v>0 for r in rows for v in r[k]['mixed_margins']),eos_correct=sum(r[k]['eos_correct'] for r in rows),eos_physical=sum(r[k]['eos_physical'] for r in rows),eventless=sum(r[k]['eventless'] for r in rows)) for k in ('stock','fixed_direction','direction','sham')})
 (a.dir/('cross_summary.json' if a.cross_only else 'summary.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print({k:v for k,v in result.items() if k not in ('cross','rows')})
 for x in cross:
  print('cross',x['seed'],x['mode'],x['physical_pairs']);
  for z in x['selected']:
   if 'cross' in z:print(z['i'],z['history'],z['pos'],z['target'],z['old_rival'],z['new_rival'],[round(s['margin'],5) for s in z['cross']], 'fixed', [round(z[k],5) for k in ('W_only','read_only','interaction','delta')], 'cos',round(z['read_cos'],6))
 for r in rows:print('online',r['seed'],r['boundary'],[r[k]['free_by_case'] for k in ('before','stock','fixed_direction','direction','sham')],r['matched'],r['direction_status'],r['direction_anchor_violations'],r['sham_anchor_violations'],r['max_abs_norm_difference'],r['matched_path_norm'],r['preserved_pre_free'],r['bank_direction_rows'],r['bank_sham_rows'])
