"""Wave16 actual completed run accounting: independent fixtures vs replay, explicit scope."""
import argparse,collections,glob,json,math,statistics
from pathlib import Path
C=collections.Counter
def mean(v):return statistics.mean(v) if v else None
def prefix(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return n
def free_stats(rows):
    if not rows:return dict(n=0)
    return dict(n=len(rows),complete=sum(x['correct'] for x in rows),first_correct=sum(x['first_correct'] for x in rows),
                content_correct=sum(x['correct_prefix']>=len(x['expect'])-1 for x in rows),prefix_sum=sum(x['correct_prefix'] for x in rows),
                eos_at_expected_position=sum(len(x['decision'])==len(x['expect']) and x['decision'][-1]==50256 for x in rows),
                early_eos=sum(bool(x['decision']) and x['decision'][-1]==50256 and len(x['decision'])<len(x['expect']) for x in rows),
                stops=dict(C(x['finish'] for x in rows)),decisions=[x['decision'] for x in rows],ticks=sum(x['ticks'] for x in rows))
def geometry(r):
    eos=[u for u in r['updates'] if u['target']==50256];content=[u for u in r['updates'] if u['target']!=50256]
    def group(rows):
        v=[u for u in rows if u['info']['applied']];p=[x['margin_after']-x['margin_before'] for u in rows for x in u['prior'] if not x['same_label']]
        b=[x['margin_after']-x['margin_before'] for u in rows for x in u.get('bank_prior',[]) if not x['same_label']]
        pp=[x for u in v for x in u['prior'] if not x['same_label'] and x['dot_before']>0]
        return dict(n=len(rows),projected=len(v),mean_self_ratio=mean([u['info']['self_ratio'] for u in v]),min_self_ratio=min([u['info']['self_ratio'] for u in v],default=None),
                    mean_scale=mean([u['info'].get('scale',1.) for u in v]),cap_count=sum(u['info'].get('scale',1.)>=2.49999 for u in v),
                    rank_counts=dict(C(u['info']['rank'] for u in v)),prior_pairs=len(p),mean_prior_margin_delta=mean(p),prior_erosion=sum(x< -1e-5 for x in p),
                    bank_pairs=len(b),bank_mean_margin_delta=mean(b),bank_erosion=sum(x< -1e-5 for x in b),
                    projected_positive_prior_max_dot=max([abs(x['dot_after']) for x in pp],default=None))
    return dict(eos=group(eos),content=group(content))
def sequence(r):
    f=r['final'];tt=r['teacher'];t=[x for q in tt for x in q['rows']]
    parity=sum(x['rows'][0]['features']==y['rows'][0]['features'] and x['rows'][0]['input']==y['rows'][0]['input'] for x,y in zip(f,tt))
    return dict(seed=r['seed'],arm=r['arm'],prefix_role=r.get('prefix_role',False),waves=r['waves'],length=r['length'],physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],owners=r['verified_owners'],public_calls=r['public_calls'],teacher_calls=r['teacher_calls'],
                final=free_stats(f),measurements=[dict(wave=x['wave'],stats=free_stats(x['rows'])) for x in r['measurements']],
                teacher=dict(n=len(tt),all_correct=sum(all(x['argmax']==x['expected'] for x in q['rows']) for q in tt),correct_positions=sum(x['argmax']==x['expected'] for x in t),
                             positions=len(t),source_first_parity=parity,by_position={str(pos):dict(n=len([x for x in t if x['pos']==pos]),correct=sum(x['argmax']==x['expected'] for x in t if x['pos']==pos),
                             fresh=sum(x['fresh'] for x in t if x['pos']==pos)) for pos in range(r['length']+1)}),geometry=geometry(r))
def trajectory_stats(rows):
    # Every actual native/experimental token event. No future response used in gate.
    known=[x for x in rows if x.get('expected') is not None];neg=[x for x in rows if x.get('expected') is None]
    def direct(q):
        return {eid for call in q['calls'] if call.get('phase','source')=='source' and call['top_k']==5 for eid in call['chosen']['top_episode_ids']}
    def positive(q):
        return {i for d in q['distributions'] for e in d['evidence'] for ids in e['head_ancestry'].values() for i in ids}
    pos=C();per=collections.defaultdict(C);cos=[];kind=C();statuses=C();native_exp=C()
    for q in known+neg:
        for d in q['distributions']:
            p=d['pos'];pos['all']+=1
            if q['expected'] is not None:per[p]['known']+=1
            for e in d['evidence']:
                positive_vote=bool(e['votes']);raw_pos=bool(e['raw_votes']);statuses[e['status']]+=1
                pos['positive']+=positive_vote;pos['raw_positive']+=raw_pos
                if positive_vote:per[p]['positive']+=1
                if q.get('target_owner') is not None and q['target_owner'] in [i for ids in e['head_ancestry'].values() for i in ids]:per[p]['intended_owner']+=1
                if q.get('target_owner') is not None and any(i!=q['target_owner'] for ids in e['head_ancestry'].values() for i in ids):per[p]['wrong_owner']+=1
                m=e['diagnostics'].get('trajectory_reference')
                if m:
                    kind[m.get('kind',m['status'])]+=1
                    if m.get('position_cos') is not None:
                        cos.append((p,m.get('onset_cos'),m['position_cos'],m.get('native_recall_present'),m['status']))
                    if m.get('status')=='positive_position_reference':native_exp['position_positive']+=1;native_exp['experimental_lease_positive']+=m.get('kind')=='bounded_prior_source_lease';native_exp['native_recalled_position_positive']+=m.get('kind')=='native_recalled_position'
                if p>0 and q.get('target_owner') is not None:pos['later_raw_positive']+=raw_pos;pos['later_actual_positive']+=positive_vote
    d=dict(n=len(rows),known=len(known),negative=len(neg),complete=sum(x['decoder']==x['expected'] for x in known),first_correct=sum(x['decoder'][:1]==x['expected'][:1] for x in known),
           content_correct=sum(prefix(x['decoder'],x['expected'])>=len(x['expected'])-1 for x in known),prefix_sum=sum(prefix(x['decoder'],x['expected']) for x in known),
           source_correct=sum(x['target_owner'] in direct(x) for x in known),source_wrong=sum(bool(direct(x)-{x['target_owner']}) for x in known),negative_source=sum(bool(direct(x)) for x in neg),
           positive_intended_owner=sum(x['target_owner'] in positive(x) for x in known),positive_wrong_owner=sum(bool(positive(x)-{x['target_owner']}) for x in known),negative_positive=sum(bool(positive(x)) for x in neg),
           negative_decoder=sum(bool(x['decoder']) for x in neg),ticks=sum(x['ticks'] for x in rows),status=dict(statuses),positions=dict(pos),per_position={str(k):dict(v) for k,v in per.items()},
           experimental_kinds=dict(kind),experimental_counts=dict(native_exp),decisions=[(x['i'],x['expected'],x['decoder']) for x in rows])
    pp=collections.defaultdict(list)
    for x in cos:pp[x[0]].append(x)
    d['cosines']={str(p):dict(n=len(v),onset=mean([x[1] for x in v if x[1] is not None]),position=mean([x[2] for x in v]),greater=sum(x[1] is not None and x[2]>x[1] for x in v),positive=sum(x[2]>0 for x in v),native_recall=sum(bool(x[3]) for x in v)) for p,v in pp.items()}
    return d
def trajectory(r):
    arms=sorted({x['arm'] for x in r['queries']});return dict(seed=r['seed'],arm=r.get('arm',r.get('training_arm')),mode=r.get('mode','control'),eligible=r.get('eligible',True),event_mode=r.get('event_mode',False),physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],owners=r['verified_owners'],public_calls=r['public_calls'],teacher_calls=r['teacher_calls'],
                 controls=free_stats(r['control']['final']),promoted_controls=free_stats(r.get('controls',[])),post_controls=free_stats(r.get('post_controls',[])),training=r.get('training',{}),arms={a:trajectory_stats([x for x in r['queries'] if x['arm']==a]) for a in arms},
                 position_rows=sum(len(v) for v in r.get('positions',{}).values()),position_distinct={str(eid):len(set(x['prediction_sha'] for x in p)) for eid,p in r.get('positions',{}).items()})
def recovery(r):
    groups={str(n):free_stats([x for x in r['queries'] if x['extra_windows']==n]) for n in (0,1,2,4)}
    for n,v in groups.items():
        rr=[x for x in r['queries'] if x['extra_windows']==int(n)]
        v['actual_recovery']=[x['recovery'] for x in rr]
    return dict(seed=r['seed'],arm=r['arm'],physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],owners=r['verified_owners'],public_calls=r['public_calls'],teacher_calls=r['teacher_calls'],groups=groups)
def retention(r):
    return dict(seed=r['seed'],physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],owners=r['verified_owners'],public_calls=r['public_calls'],teacher_calls=r['teacher_calls'],drift=r['drift'],groups={g['arm']:free_stats(g['rows']) for g in r['groups']})
def teacher_position(r):
    arms={}
    for arm in sorted({x['arm'] for x in r['queries']}):
        rr=[q for q in r['queries'] if q['arm']==arm];d=[v for q in rr for v in q['distributions']]
        pos=collections.defaultdict(list)
        for q in rr:
            for v in q['distributions']:
                for e in v['evidence']:
                    m=e['diagnostics'].get('trajectory_reference')
                    if m and m.get('position_cos') is not None:pos[v['pos']].append(m)
        arms[arm]=dict(n=len(rr),target_positions=len(d),argmax_correct=sum(x['target']==x['decision_argmax'] for x in d),all_teacher_correct=sum(all(x['target']==x['decision_argmax'] for x in q['distributions']) for q in rr),rank_median=statistics.median(x['rank'] for x in d),
                        ordinal={str(p):dict(n=len(ms),onset_mean=mean([m['onset_cos'] for m in ms if m['onset_cos'] is not None]),position_mean=mean([m['position_cos'] for m in ms]),position_better=sum(m['onset_cos'] is not None and m['position_cos']>m['onset_cos'] for m in ms),within_top1=sum(m.get('within_rank')==1 for m in ms),owner_top1=sum(m.get('owner_rank')==1 for m in ms),lease_positive=sum(m.get('kind')=='bounded_prior_source_lease' for m in ms)) for p,ms in pos.items()})
    return dict(seed=r['seed'],physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],owners=r['verified_owners'],public_calls=r['public_calls'],teacher_calls=r['teacher_calls'],arms=arms)
def alignment(r):
    return dict(seed=r['seed'],physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],owners=r['verified_owners'],public_calls=r['public_calls'],teacher_calls=r['teacher_calls'],
                groups=[dict(arm=g['arm'],training_ticks=g['training_ticks'],sll=g['sll'],projector_sha=g['projector_sha'],controls=free_stats(g['controls']),arms={a:trajectory_stats([q for q in g['queries'] if q['arm']==a]) for a in sorted({q['arm'] for q in g['queries']})}) for g in r['groups']])
def build(d):
    seq=[sequence(json.loads(f.read_text())['result'])|{'file':str(f.relative_to(d))} for f in sorted(d.glob('sequence_*.json'))+sorted(d.glob('early/sequence_*.json'))]
    tr=[trajectory(json.loads(f.read_text())['result'])|{'file':f.name} for f in sorted(d.glob('guard_*.json'))+sorted(f for f in d.glob('position_*.json') if f.name!='position_teacher.json')]
    re=[recovery(json.loads((d/'recovery.json').read_text())['result'])] if (d/'recovery.json').exists() else []
    rt=[retention(json.loads((d/'retention.json').read_text())['result'])] if (d/'retention.json').exists() else []
    tp=[teacher_position(json.loads((d/'position_teacher.json').read_text())['result'])] if (d/'position_teacher.json').exists() else []
    al=[alignment(json.loads(f.read_text())['result'])|{'file':f.name} for f in sorted(d.glob('alignment*.json'))]
    counts={k:sum(r[k] for r in seq+tr+re+rt+tp+al) for k in ('physical_ticks','training_ticks','sll','owners','public_calls','teacher_calls')}
    out=dict(standalone=seq,trajectory=tr,recovery=re,retention=rt,teacher_position=tp,alignment=al,prefix_geometry=json.loads((d/'prefix_geometry.json').read_text()),total=counts,calibration=json.loads((d/'calibration.json').read_text()))
    (d/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',required=True,type=Path);a=p.parse_args();build(a.dir)
