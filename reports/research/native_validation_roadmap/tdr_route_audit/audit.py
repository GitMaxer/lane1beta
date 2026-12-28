#!/usr/bin/env python3
"""Independent, stdlib-only audit of public pinned native TDR studies.

No imports of native runtime, training, score reconstruction or new policy.
Historical receipts are immutable, matched by explicit case and owner. Optional
--fetch-public downloads only the exact manifest-listed public Git blobs.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
import urllib.request

PHASE='0a3f05b8998a816a276321a3224cec2fca090082'
ROUTE='b0e7f9a7a9b5b780bf866d9a47b4d3bb8727283c'
RUNTIME='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
SOURCE='a352312e1feddc8a0db04be4af42655a156bafc4'
EOS=50256; VOCAB=50257; WIDTH=516
PINS={'phase':(PHASE,'tdr-phase-factorial'),'route':(ROUTE,'tdr-proposal-route')}
HEX=re.compile(r'[0-9a-f]{64}')


def need(ok,msg):
    if not ok: raise ValueError(msg)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def check_blob(raw,m):
    need(len(raw)==m['size'],'blob size mismatch '+m['rel'])
    need(sha(raw)==m['sha256'],'blob SHA256 mismatch '+m['rel'])
    need(hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==m['git_blob_sha'],'Git blob SHA mismatch '+m['rel'])


def verify_inputs(root,manifest,fetch=False):
    seen=set()
    for m in manifest:
        kind=m['kind'];rel=PurePosixPath(m['rel']);pin,route=PINS[kind]
        need(not rel.is_absolute() and '..' not in rel.parts and m['commit']==pin and m['path']==f'tools/probes/ca3_fix/results/{route}/{rel}', 'manifest path/pin mismatch')
        key=(kind,str(rel));need(key not in seen,'duplicate manifest path');seen.add(key)
        resolved=root/kind/str(rel)
        if fetch and not resolved.exists():
            raw=urllib.request.urlopen(f'https://raw.githubusercontent.com/GitMaxer/lane1beta/{pin}/{m["path"]}',timeout=60).read()
            check_blob(raw,m);resolved.parent.mkdir(parents=True,exist_ok=True);resolved.write_bytes(raw)
        check_blob(resolved.read_bytes(),m)
    checks=[]
    for p in sorted(root.rglob('*SHA256SUMS')):
        need((p.relative_to(root).parts[0],str(PurePosixPath(*p.relative_to(root).parts[1:]))) in seen,'unlisted checksum manifest')
        for l in p.read_text().splitlines():
            wanted,name=l.split(maxsplit=1);name=name.lstrip('*');q=PurePosixPath(name)
            need(bool(HEX.fullmatch(wanted)) and not q.is_absolute() and '..' not in q.parts,'invalid checksum manifest entry')
            f=p.parent/name;need(sha(f.read_bytes())==wanted,'published SHA256SUMS mismatch '+str(f))
            checks.append(str(f.relative_to(root)))
    return dict(pinned_blobs=len(manifest),pinned_bytes=sum(m['size'] for m in manifest),published_checksum_entries=len(checks),all_verified=True)


def read_jsonl(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for i,line in enumerate(f,1):
            try:yield json.loads(line)
            except json.JSONDecodeError as exc:raise ValueError(f'{path}:{i}: incomplete/malformed raw receipt') from exc


def tensor_hash(values,width):
    """Independent typed SHA of supplied float32 vector, not score recovery.

    Historic exact data_sha256 source a352312e/ziwago/organism/trainer_handoff.py
    tags a native dense tensor with dtype/shape and inner bytes digest. The
    provided JSON values are already exact finite FP32 roundtrip values.
    """
    need(isinstance(values,list) and len(values)==width and all(type(x) in (float,int) and math.isfinite(x) for x in values),'invalid stored native read vector')
    buf=struct.pack('<'+str(width)+'f',*values)
    payload=str(('torch.float32',(width,))).encode('ascii')+b'\0'+hashlib.sha256(buf).digest()
    return sha(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(payload))+payload)


def read_hash(values):return tensor_hash(values,WIDTH)

def validate_free(rec,case):
    r=rec['row'];key=case['key'];where=rec['arm']+'/'+rec['label']+'/'+key
    need(rec['case']==r['case_id']==key and r['family']==case['family'] and r['split']==case['split'] and r['target']==case['target'],where+': identity mismatch')
    need(r['native_surface_verified'] is True and bool(HEX.fullmatch(r['observed_receipt_sha256'])),where+': invalid native proof marker')
    ranks=r['full_rank'];dec=r['raw_decisions'];dist=r['distributions'];n=len(ranks)
    need(0<n==len(dec)==len(dist)==r['decision_count'],where+': incomplete distribution')
    prefix=[];eventless=0;observed_ticks=0
    for p,(m,d,c) in enumerate(zip(ranks,dist,dec)):
        need(m['position']==d['position']==c['position']==p and m['prefix']==d['prefix']==prefix,where+': prefix/position mismatch')
        e=m['eventful'];need(type(e) is bool and e is d['eventful'] is c['eventful'] and m['full_vocabulary_count']==c['vocabulary']==VOCAB,where+': event/vocab mismatch')
        need(read_hash(d['read']['values'])==d['read']['sha']==m['feature_sha256'] and bool(HEX.fullmatch(d['score_sha'])),where+': read SHA or raw score SHA format mismatch')
        need([v['tick'] for v in d['visible_frames']]==m['frame_ticks'],where+': visible frame timing mismatch')
        before,after=m['tick_before'],m['tick_after'];need(after>before and m['physical_frame_ticks']==list(range(before+1,after+1)),where+': physical frame coverage mismatch');observed_ticks+=after-before
        if e:
            token=c['selected'];need(type(token) is int and 0<=token<VOCAB and token==c['argmax']==m['winner']==d['winner'] and c['status']=='selected_by_search',where+': native committed decision mismatch')
            prefix.append(token)
            need(c['raw_eos']['available'] is True and c['raw_eos']['eos_token_id']==EOS,where+': EOS evidence mismatch')
            if token==EOS:need(p==n-1,where+': response continued after EOS')
        else:
            eventless+=1;need(p==n-1 and c['selected'] is None and d['winner'] is None and c['status']=='no_mesh_event' and m['margin'] is None and c['raw_eos']['available'] is False,where+': eventless decision promoted to answer')
    need(prefix==r['decision_ids'] and eventless==r['eventless_decisions'] and observed_ticks<=r['physical_ticks'],where+': actual free decision or tick accounting mismatch')
    learned=bool(prefix and prefix[-1]==EOS and not eventless)
    finish='learned_eos' if learned else ('no_mesh_event' if eventless else 'token_budget')
    need(r['learned_eos'] is learned and r['finish_reason']==finish and [t for t in prefix if t!=EOS]==r['surface_ids'],where+': native termination mismatch')
    exact=learned and prefix==[case['target'],EOS] and not eventless
    need(r['exact_eos'] is exact and r['first_correct'] is bool(prefix and prefix[0]==case['target']),where+': exact content+EOS/first label mismatch')
    if exact:need(r['observed_output'].strip()==case['color'] and r['content_exact'] is True,where+': exact native surface mismatch')
    return dict(case=key,family=case['family'],split=case['split'],color=case['color'],target=case['target'],available=ranks[0]['eventful'],all_eventful=not eventless,exact=exact,first_correct=bool(prefix and prefix[0]==case['target']),margin=ranks[0]['margin'],rank=ranks[0].get('rank'),worst_rank=ranks[0].get('worst_rank'),output=r['observed_output'],decision_ids=prefix,read_sha=dist[0]['read']['sha'],score_sha=dist[0]['score_sha'],receipt_sha=r['observed_receipt_sha256'],physical_ticks=r['physical_ticks'],calls=n)


def counts(rows):
    def cell(xs):return dict(n=len(xs),available=sum(x['available'] for x in xs),all_eventful=sum(x['all_eventful'] for x in xs),exact=sum(x['exact'] for x in xs))
    result={}
    for family in ('A','B'):
        rr=[r for r in rows if r['family']==family];result[family]=cell(rr)|{'heldout':cell([r for r in rr if r['split']=='heldout']), 'train':cell([r for r in rr if r['split']=='train']), 'colors':{c:cell([r for r in rr if r['color']==c]) for c in sorted({r['color'] for r in rr})}}
    return result


def load_native(path):
    start=None;end=None;pending={};panels={};raw_panels={};owners={};controls=[];train=[];gate=None
    for x in read_jsonl(path):
        stage=x['stage']
        if stage=='start':
            need(start is None and x['source_commit']==SOURCE and x['runtime']==RUNTIME,'native runtime/source mismatch');start=x
            cases={v['key']:v for v in x['cases']};need(len(cases)==len(x['cases'])==16,'native case inventory mismatch')
        elif stage=='free':
            k=(x['arm'],x['label']);need(k not in panels,'free after completed panel');p=pending.setdefault(k,{})
            need(x['case'] in cases and x['case'] not in p,'missing/duplicate case');p[x['case']]=(validate_free(x,cases[x['case']]),x['row'])
        elif stage=='restore':
            k=x['arm'],x['label'];need(x['exact'] is True and k in pending and x['n']==16 and set(pending[k])==set(cases),'missing/partial panel or restore')
            p=pending.pop(k);panels[k]={c:p[c][0] for c in cases};raw_panels[k]={c:p[c][1] for c in cases};owners[k]=x['owner']
        elif stage=='train':
            need(all(type(c['updated']) is bool for c in x['credits']) and len(x['credits'])==x['declared_positions'] and sum(c['updated'] for c in x['credits'])==x['receipt']['spiking_token_updates'] and x['after']['clock']-x['before']['clock']==x['ticks'],'actual native training credit/clock mismatch')
            train.append(x)
        elif stage=='A_gate':
            need(gate is None,'duplicate A gate');gate=x
        elif stage in ('phase_pair','route_panel','same_owner_gate','arm_restore'):controls.append(x)
        elif stage=='summary':
            need(end is None,'duplicate terminal summary');end=x
    need(start is not None and end is not None and end['status']=='complete' and not pending and gate is not None,'incomplete raw native study')
    acq=panels['control','after_A360'];exact_A=sum(r['exact'] for r in acq.values() if r['family']=='A')
    need(exact_A==gate['A_exact'] and gate['passed'] is (exact_A==8) and owners['control','after_A360']==gate['owner'],'strict A gate mismatch')
    need(gate['passed'] or not any(x['family']=='B' for x in train),'B training despite failed A gate')
    for x in controls:
        if x['stage']=='same_owner_gate':
            need(x['owner']==gate['owner'] and x['owner_exact'] is True and x['exact_raw']==16 and raw_panels[x['arm'],'preB_repeat']==raw_panels['control','after_A360'],'same-owner preB gate mismatch')
        if x['stage']=='arm_restore':need(x['exact'] is True and x['owner']==gate['owner'],'terminal arm rollback mismatch')
    return dict(start=start,panels=panels,raw=raw_panels,owners=owners,controls=controls,gate=gate,train=train,
                totals=dict(free=16*len(panels),partial_free=0,eval_ticks=sum(r['physical_ticks'] for p in panels.values() for r in p.values()),
                            train_ticks=sum(x['ticks'] for x in train),updates=sum(c['updated'] for x in train for c in x['credits']),restored_panels=len(panels),
                            rehashed_reads=sum(r['calls'] for p in panels.values() for r in p.values())))


def match_summary(native,summary,phase=True):
    for k in ('free','partial_free','eval_ticks','train_ticks','updates','restored_panels'):
        sk=k if phase or k!='restored_panels' else 'panel_restores'
        value=summary[sk]
        if not phase and k=='restored_panels' and isinstance(value,list):value=len(value)
        need(native['totals'][k]==value,'reported summary counter mismatch '+k)
    if phase:
        need(set(summary['panels'])=={'/'.join(k) for k in native['panels']},'phase summary panel inventory mismatch')
        for key,panel in native['panels'].items():
            derived=counts(list(panel.values()));reported=summary['panels']['/'.join(key)]
            for f in ('A','B'):
                x=derived[f];y=reported[f]
                need((x['exact'],x['available'],x['all_eventful'],x['heldout']['exact'])==(y['exact'],y['available'],y['all_decisions_eventful'],y['heldout']),'phase summary numerator mismatch')
                need({c:v['exact'] for c,v in x['colors'].items()}==y['per_color'],'phase color summary mismatch')
                for rr in y['rows']:
                    r=panel[rr['case_id']];need((r['decision_ids'],r['exact'],r['available'],r['margin'],r['receipt_sha'])==(rr['decision_ids'],rr['exact_eos'],rr['onset_available'],rr['onset_margin'],rr['observed_receipt_sha256']),'phase raw row summary mismatch')
    else:
        def prior_panel(key,reported):
            panel=native['panels'][key];derived=counts(list(panel.values()))
            for f in ('A','B'):
                x=derived[f];y=reported[f]
                need((x['exact'],x['available'],x['all_eventful'],x['heldout']['exact'])==(y['exact'],y['available'],y['all_decisions_eventful'],y['heldout']),'prior panel count mismatch')
                need(sum(r['first_correct'] for r in panel.values() if r['family']==f)==y['onset_correct'] and {c:v['exact'] for c,v in x['colors'].items()}==y['per_color'],'prior onset/color count mismatch')
                need({r['case'] for r in y['decisions']}=={r['case'] for r in panel.values() if r['family']==f},'prior decision identity mismatch')
                for rr in y['decisions']:
                    r=panel[rr['case']];need((r['decision_ids'],r['exact'],r['available'],r['rank'],r['margin'])==(rr['output'],rr['exact'],rr['available'],rr['rank'],rr['margin']),'prior raw row summary mismatch')
        prior_panel(('control','after_A360'),summary['acquisition'])
        for arm,doses in summary['arms'].items():
            for dose,d in doses.items():prior_panel((arm,'after_B'+dose),d['families'])
        for mode,d in summary.get('route_panels',{}).items():prior_panel(('bank-separate','route_'+mode),d['families'])
    need('exit 0' in summary['guard'],'incomplete process guard')


def compare_history(now,prior):
    common=set(now['raw'])&set(prior['raw']);panels={}
    for key in sorted(common):
        a,b=now['raw'][key],prior['raw'][key];need(set(a)==set(b),'historical case inventory mismatch')
        equal=sum(a[c]==b[c] for c in a);need(equal==len(a),'historical exact raw mismatch')
        panels['/'.join(key)]=equal
    return dict(panels=panels,raw_equal=sum(panels.values()),n=sum(len(now['raw'][k]) for k in common),owner_digest_not_asserted=True)


def interaction(cells):
    """Paired exact outcomes; [train/read ON/ON, ON/OFF, OFF/ON, OFF/OFF]."""
    need(len(cells)==4 and all(type(x) is bool for x in cells),'invalid factorial cells')
    a,b,c,d=map(int,cells)
    return dict(read_off_given_train_on=b-a,read_off_given_train_off=d-c,train_off_given_read_on=c-a,train_off_given_read_off=d-b,interaction=d-c-b+a)


def factorial(native):
    result={}
    for dose in (120,240,360):
        cells=[('control',f'after_B{dose}'),('cue-off',f'phase_train_control_read_cue-off_B{dose}'),('control',f'phase_train_cue-off_read_control_B{dose}'),('cue-off',f'after_B{dose}')]
        for i,j in [(0,1),(3,2)]:
            a,b=cells[i],cells[j];matches=[x for x in native['controls'] if x['stage']=='phase_pair' and x['dose']==dose and x['train_arm']==a[0] and x['read_arm']==b[0]]
            need(len(matches)==1 and matches[0]['exact'] is True and native['owners'][a]==native['owners'][b]==matches[0]['owner'],'phase cross-read owner mismatch')
            p1=counts(list(native['panels'][a].values()));p2=counts(list(native['panels'][b].values()));m=matches[0]
            need([p1['A']['exact'],p1['B']['exact'],p2['A']['exact'],p2['B']['exact']]==[m['stock_A'],m['stock_B'],m['alt_A'],m['alt_B']],'native phase_pair reported count mismatch')
        p=[native['panels'][k] for k in cells]
        rows=[]
        for case in p[0]:
            row=[q[case] for q in p];v=[r['exact'] for r in row]
            rows.append(dict(case=case,family=row[0]['family'],split=row[0]['split'],color=row[0]['color'],cells=[{k:r[k] for k in ('exact','available','all_eventful','margin','rank','output','decision_ids','receipt_sha')} for r in row],effects=interaction(v)))
        group={}
        for family in ('A','B'):
            rr=[r for r in rows if r['family']==family];effects={}
            for name in rr[0]['effects']:
                effect=[r['effects'][name] for r in rr]
                effects[name]=dict(sum=sum(effect),positive=sum(e>0 for e in effect),negative=sum(e<0 for e in effect),zero=sum(e==0 for e in effect),case_values={r['case']:r['effects'][name] for r in rr})
            group[family]=effects
        result[str(dose)]=dict(cell_order=['on/on','on/off','off/on','off/off'],cell_counts=[counts(list(q.values())) for q in p],per_case=rows,paired_effects=group)
    return result


def proposal_audit(path,native):
    paired=[];pending=None;current=None;free_by_case=defaultdict(list);train_by_wave=Counter();counts_by=Counter()
    for x in read_jsonl(path):
        if x['stage']=='proposal_receipt':need(pending is None,'unpaired proposal receipt');pending=x
        if x['stage']=='actual_proposal':
            a=pending;need(a is not None,'missing proposal receipt');pending=None
            for key in ('arm','wave','case','position','selected','omitted'):need(a[key]==x[key],'proposal→actual identity mismatch '+key)
            need(a['active_vocab']==a['actual_native_score_n']==len(a['selected'])==x['actual_readout_count']==5 and len(set(a['selected']))==5 and x['actual_output_vocab']==VOCAB and a['proposal_role']=='mesh_context_address','admitted proposal changed native vocabulary or selected count')
            omitted=x['omitted'];need(type(omitted) is bool and omitted==(x['arm']=='cue-off'),'physical cue arm mismatch')
            need((x['actual_tdr_count']==0 and x['actual_tdr_norm']==0.) if omitted else (x['actual_tdr_count']==5 and math.isclose(x['actual_tdr_norm'],1.,abs_tol=1e-6)), 'real physical cue count/norm mismatch')
            if x['training']:
                need(x['wave'] is not None and x['case'] is None,'proposal training identity mismatch');train_by_wave[x['arm'],x['wave']]+=1
            else:
                if x['case'] is not None:current=(x['arm'],*x['case'])
                need(current is not None and current[0]==x['arm'],'unbound physical free proposal')
                free_by_case[current].append(x['position'])
            counts_by['train' if x['training'] else 'free','zero' if omitted else 'on']+=1
            paired.append(x)
    need(pending is None,'trailing unpaired proposal')
    expected_train={(x['arm'],x['wave']):x['declared_positions'] for x in native['train'] if x['family']=='B'}
    need(dict(train_by_wave)==expected_train,'actual proposal training distribution count mismatch')
    expected_free={(a,l,k):list(range(r['calls'])) for (a,l),p in native['panels'].items() if l.startswith(('after_B','phase_train_')) for k,r in p.items()}
    need(dict(free_by_case)==expected_free,'proposal/free actual per-case distribution inventory mismatch')
    return dict(pairs=len(paired),zero=sum(x['omitted'] for x in paired),by_phase={'/'.join(k):v for k,v in sorted(counts_by.items())},matched_free_rows=len(expected_free),matched_train_waves=len(expected_train),verified=True)


def route_audit(path,native):
    modes=('anchor','conflict-cue-off','anchor-conflict-cue-off');current={};pending=[];records=defaultdict(dict)
    for x in read_jsonl(path):
        if x['stage'] not in ('bank_anchor','route_cue','route_cue_actual'):continue
        pending.append(x)
        if len(pending)<3:continue
        a,b,c=pending;pending=[];need([q['stage'] for q in (a,b,c)]==['bank_anchor','route_cue','route_cue_actual'],'route triplet ordering mismatch')
        mode=a['mode'];need(mode in modes and b['mode']==c['mode']==mode and a['case']==b['case']==c['case'],'route triplet identity mismatch')
        if a['case'] is not None:current[mode]=a['case'][1]
        need(mode in current and a['eligible'] is True and len(a['selected_ids'])==1 and a['pole']==a['selected_ids'][0] and a['reason']=='observed_exact_pole_domain' and a['anchor_key'] is not None,'route without unique observed CA3 registered source domain')
        conflict=a['anchor_route']!=a['stock_route'];need(a['conflict'] is b['conflict'] is c['conflict'] is conflict,'route conflict not source-bound')
        omitted=mode!='anchor' and conflict;changed_bank=mode!='conflict-cue-off' and conflict
        need(b['omitted'] is omitted and (a['stock_sha']!=a['actual_sha']) is changed_bank and (b['before_sha']!=b['actual_sha']) is omitted,'route source modification mismatch')
        need(c['tdr_norm']==b['actual_norm'] and c['actual_candidates']==len(b['selected'])==5 and c['actual_vocab']==VOCAB and (b['actual_norm']==0. if omitted else b['before_norm']==b['actual_norm']),'real route physical input or output inventory mismatch')
        key=(current[mode],b['position']);need(key not in records[mode],'duplicate route decision');records[mode][key]=dict(conflict=conflict,omitted=omitted,bank_changed=changed_bank,stock_route=a['stock_route'],anchor_route=a['anchor_route'],pole=a['pole'],anchor_key=a['anchor_key'],tdr_norm=b['actual_norm'],bank_score_before=a['stock_sha'],bank_score_after=a['actual_sha'],source_before=b['before_sha'],source_after=b['actual_sha'])
    need(not pending and set(records)==set(modes),'partial route triplets')
    base=('bank-separate','after_B360');result={};conflicts=None
    for mode in modes:
        key=('bank-separate','route_'+mode);p=native['panels'][key]
        matches=[x for x in native['controls'] if x['stage']=='route_panel' and x['mode']==mode]
        cc=counts(list(p.values()))
        need(len(matches)==1 and native['owners'][key]==native['owners'][base]==matches[0]['owner'] and cc['A']['exact']==matches[0]['A_exact'] and cc['B']['exact']==matches[0]['B_exact'],'route owner/reported exact counts changed')
        expected={(case,i) for case,r in p.items() for i in range(r['calls'])};need(set(records[mode])==expected,'route actual per-case call count mismatch')
        current_conflict={k for k,v in records[mode].items() if v['conflict']}
        if conflicts is None:conflicts=current_conflict
        else:need(current_conflict==conflicts,'route conflict identities differ across modes')
        result[mode]=dict(calls=len(expected),eligible=len(expected),conflicts=len(current_conflict),omitted=sum(v['omitted'] for v in records[mode].values()),bank_changed=sum(v['bank_changed'] for v in records[mode].values()),case_exact_raw_equal=sum(native['raw'][key][c]==native['raw'][base][c] for c in p),first_read_changed=sum(p[c]['read_sha']!=native['panels'][base][c]['read_sha'] for c in p),first_score_changed=sum(p[c]['score_sha']!=native['panels'][base][c]['score_sha'] for c in p),counts=counts(list(p.values())))
    p=[native['panels'][base]]+[native['panels']['bank-separate','route_'+m] for m in modes]
    result['triplets']={mode:[dict(case=k[0],position=k[1],**v) for k,v in sorted(records[mode].items())] for mode in modes}
    result['stock']=counts(list(p[0].values()));result['conflict_decisions']=[dict(case=k[0],position=k[1]) for k in sorted(conflicts)]
    result['per_case']=[dict(case=k,conflict=any(c==k for c,pos in conflicts),cells=[{q:v[k][q] for q in ('exact','available','rank','margin','output','decision_ids','read_sha','score_sha')} for v in p],effects=interaction([v[k]['exact'] for v in p])) for k in p[0]]
    # Route factorial effects use order stock, anchor, suppression, joint;
    # generic interaction labels are renamed below to prevent train/read confusion.
    for r in result['per_case']:
        e=r['effects'];r['effects']={'anchor_given_no_suppression':e['read_off_given_train_on'],'anchor_given_suppression':e['read_off_given_train_off'],'suppression_given_no_anchor':e['train_off_given_read_on'],'suppression_given_anchor':e['train_off_given_read_off'],'interaction':e['interaction']}
    return result


def source_audit(path,native):
    expected={(a,l,k):r for (a,l),p in native['panels'].items() for k,r in p.items()};found=defaultdict(set);rehashes=0
    for x in read_jsonl(path):
        stage=x['stage']
        if stage not in ('cue_receipt','source_receipt'):continue
        k=x['arm'],x['label'],x['case'];need(k in expected and k not in found[stage] and x['qualified'] is True,'source/cue receipt missing, duplicate or unqualified');found[stage].add(k)
        if stage=='source_receipt':
            need(x['eventful'] is expected[k]['available'] and tensor_hash(x['native_u'],64)==x['native_u_sha']==x['u_sha'],'source read qualification/hash mismatch');rehashes+=1
        else:
            need(set(x['sources'])=={'syntax_query','readout_context','episodic_context','tdr_context','apical_context'},'cue source inventory mismatch')
            for v in x['sources'].values():need(tensor_hash(v['values'],64)==v['sha'],'raw source vector SHA mismatch');rehashes+=1
            need(tensor_hash(x['mesh_state'],64)==x['mesh_sha'] and tensor_hash(x['transmitted'],64)==x['transmitted_sha'],'raw mixed/transmitted vector SHA mismatch');rehashes+=2
    need(all(found[k]==set(expected) for k in ('cue_receipt','source_receipt')),'incomplete cue/source receipt coverage')
    return dict(cue=len(expected),source=len(expected),all_qualified=True,rehashes=rehashes)


def prior_cue(path,native):
    pairs=[];off=[];pending=None
    for x in read_jsonl(path):
        if x['stage']=='proposal_receipt':need(pending is None,'prior unpaired proposal');pending=x
        elif x['stage']=='actual_proposal':
            a=pending;need(a is not None,'prior missing proposal');pending=None
            for key in ('arm','wave','case','position','selected','omitted'):need(a[key]==x[key],'prior proposal identity mismatch')
            n=5 if x['arm']=='cue-off' else 4
            need(len(x['selected'])==x['actual_readout_count']==n and x['actual_output_vocab']==VOCAB,'prior proposal count mismatch')
            omit=x['arm']!='budget3';need(x['omitted'] is omit and ((x['actual_tdr_count']==0 and x['actual_tdr_norm']==0.) if omit else (x['actual_tdr_count']==n and math.isclose(x['actual_tdr_norm'],1.,abs_tol=1e-6))),'prior real cue source mismatch');pairs.append(x)
        elif x['stage']=='true_tdr_off':need(x['zero'] is True and x['output_vocab']==VOCAB,'prior true-off source not zero');off.append(x)
    need(pending is None,'prior partial proposal receipt')
    def bind(rows,arm):
        actual_train=Counter();actual_free=defaultdict(list);current=None
        for x in rows:
            if x['training']:actual_train[x['wave']]+=1
            else:
                if x['case'] is not None:current=tuple(x['case'])
                need(current is not None,'prior source unbound case');actual_free[current].append(x['position'])
        want_train={x['wave']:x['declared_positions'] for x in native['train'] if x['family']=='B' and x['arm']==arm}
        want_free={(l,k):list(range(r['calls'])) for (a,l),p in native['panels'].items() if a==arm and l.startswith('after_B') for k,r in p.items()}
        need(dict(actual_train)==want_train and dict(actual_free)==want_free,'prior source per-case distribution count mismatch')
    for arm in sorted({x['arm'] for x in pairs}):bind([x for x in pairs if x['arm']==arm],arm)
    bind(off,'tdr-off-after-expansion')
    same_rows=0;endpoint={};match_training=0
    trains={(x['arm'],x['wave']):x for x in native['train'] if x['family']=='B'}
    for dose,wave in zip((120,240,360),(4,5,6)):
        a,b=native['raw']['cue-off',f'after_B{dose}'],native['raw']['tdr-off-after-expansion',f'after_B{dose}']
        need(a==b,'prior cue-only vs true-off raw full row mismatch');same_rows+=len(a)
        t,u=trains['cue-off',wave],trains['tdr-off-after-expansion',wave]
        need(all(t[k]==u[k] for k in ('scores','credits','ticks','declared_positions','receipt')) and all(t['after'][k]==u['after'][k] for k in ('clock','W','bank')),'prior cue-only vs true-off native train/W/bank mismatch');match_training+=1
        endpoint[str(dose)]=dict(W=t['after']['W'],bank=t['after']['bank'],clock=t['after']['clock'],whole_owner_digest_equal=t['after']['digest']==u['after']['digest'])
    return dict(raw_equal=same_rows,matched_training_waves=match_training,true_off_calls=len(off),proposal_calls={a:sum(x['arm']==a for x in pairs) for a in sorted({x['arm'] for x in pairs})},endpoint=endpoint,
                final_cells={a:counts(list(p.values())) for (a,l),p in native['panels'].items() if l=='after_B360'})


def prior_other(path,native,kind):
    result={}
    if kind=='gain':
        found=defaultdict(list);current={}
        for x in read_jsonl(path):
            if x['stage']!='actual_gain':continue
            need(x['stock_qual'] is True and x['transmitted_sha']==x['actual_presented_sha'] and x['selected_n']==5 and x['full_vocab']==VOCAB and 0<=x['g']<=1,'prior gain physical receipt mismatch')
            arm=x['arm']
            if x['training']:key=(arm,'train',x['wave'])
            else:
                if x['case'] is not None:current[arm]=tuple(x['case'])
                key=(arm,*current[arm])
            found[key].append(x)
        for arm in ('syntax-gain','readout-gain'):
            final=[x for (a,l,*rest),rr in found.items() if a==arm and l=='after_B360' for x in rr]
            need(len(final)==sum(r['calls'] for r in native['panels'][arm,'after_B360'].values()),'prior gain final actual call count mismatch')
            last_train=found[arm,'train',6];combined=last_train+final
            need(len(last_train)==24,'prior gain last training distribution count mismatch')
            result[arm]=dict(calls=sum(len(rr) for k,rr in found.items() if k[0]==arm),final_calls=len(final),mean_final_free_gain=sum(x['g'] for x in final)/len(final),final_train_calls=len(last_train),mean_final_train_gain=sum(x['g'] for x in last_train)/len(last_train),final_train_plus_free_calls=len(combined),mean_final_train_plus_free_gain=sum(x['g'] for x in combined)/len(combined),final=counts(list(native['panels'][arm,'after_B360'].values())))
    elif kind=='route':
        for mode in ('soft','uniform'):
            calls=[x for x in read_jsonl(path) if x['stage']=='bank_blend' and x['mode']==mode]
            panel=native['panels']['bank-separate','route_'+mode];base=native['panels']['bank-separate','after_B360']
            need(len(calls)==sum(r['calls'] for r in panel.values()) and native['owners']['bank-separate','route_'+mode]==native['owners']['bank-separate','after_B360'],'prior mixture call/owner mismatch')
            result[mode]=dict(calls=len(calls),eligible=sum(x['eligible'] for x in calls),changed_scores=sum(x['stock_sha']!=x['actual_sha'] for x in calls),same_exact_ids=all(panel[k]['exact']==base[k]['exact'] for k in base),final=counts(list(panel.values())))
    elif kind=='anchor':
        calls=[x for x in read_jsonl(path) if x['stage']=='bank_anchor'];panel=native['panels']['bank-separate','route_anchor'];base=native['panels']['bank-separate','after_B360']
        need(len(calls)==sum(r['calls'] for r in panel.values()) and native['owners']['bank-separate','route_anchor']==native['owners']['bank-separate','after_B360'],'prior anchor call/owner mismatch')
        need(all(x['eligible'] and len(x['selected_ids'])==1 and x['reason']=='observed_exact_pole_domain' for x in calls),'prior anchor lacks unique source domain')
        result=dict(calls=len(calls),eligible=sum(x['eligible'] for x in calls),changed_scores=sum(x['stock_sha']!=x['actual_sha'] for x in calls),base=counts(list(base.values())),anchor=counts(list(panel.values())))
    return result


def run(root,manifest):
    phase_final=json.loads((root/'phase/final-all.json').read_text());route_final=json.loads((root/'route/final-all.json').read_text())
    prior_paths={'1883':('cue/consistent-1883','1883'),'1885':('cue/consistent-1885','1885'),'route':('route/results','route'),'gain':('gain/results','gain'),'fresh':('cue/fresh','fresh'),'anchor':('anchor/results','anchor')}
    phase_paths={'1883':('1883-results','1883'),'1885':('1885-results','1885'),'anchor':('anchor-results','anchor'),'1901':('1901-results','1901')}
    result=dict(source_pins=PINS,phase={},prior={},history={},factorial={},route_source={})
    previous={}
    for tag,(sub,name) in prior_paths.items():
        r=root/'route'/sub;n=load_native(r/(name+'-native.jsonl.gz'));s=json.loads((r/(name+'-summary.json')).read_text())[tag]
        need(s==route_final[tag],'prior per-run vs final summary mismatch');match_summary(n,s,False)
        credit=r/(name+'-credit.jsonl.gz');qualification=source_audit(credit,n)
        out=dict(n['totals'],source_qualification=qualification,gate=n['gate'],complete_status=True,acquisition_counts=counts(list(n['panels']['control','after_A360'].values())),acquisition_rows=list(n['panels']['control','after_A360'].values()))
        if tag in ('1883','1885'):out['cue_isolation']=prior_cue(credit,n)
        elif tag in ('gain','route','anchor'):out['interventions']=prior_other(credit,n,tag)
        result['prior'][tag]=out
        if tag in ('1883','1885','anchor'):previous[tag]=n
    for tag,(sub,name) in phase_paths.items():
        r=root/'phase'/sub;n=load_native(r/(name+'-native.jsonl.gz'));s=json.loads((r/'summary.json').read_text())
        need(s==phase_final[tag],'phase per-run vs final summary mismatch');match_summary(n,s,True)
        credit=r/(name+'-credit.jsonl.gz');qualification=source_audit(credit,n)
        out=dict(n['totals'],source_qualification=qualification,gate=n['gate'],complete_status=True,acquisition_counts=counts(list(n['panels']['control','after_A360'].values())),acquisition_rows=list(n['panels']['control','after_A360'].values()))
        if tag in ('1883','1885'):
            out['physical_proposals']=proposal_audit(credit,n);result['factorial'][tag]=factorial(n)
        if tag=='anchor':result['route_source']=route_audit(credit,n)
        if tag in previous:
            result['history'][tag]=compare_history(n,previous.pop(tag));need(result['history'][tag]['panels']==s['historical_raw_parity'],'historical summary parity mismatch')
        result['phase'][tag]=out
    for name in ('phase','prior'):
        result[name+'_totals']={k:sum(v[k] for v in result[name].values()) for k in ('free','partial_free','eval_ticks','train_ticks','updates','restored_panels','rehashed_reads')}
        result[name+'_totals']['cue_source_vector_rehashes']=sum(v['source_qualification']['rehashes'] for v in result[name].values())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('source_manifest.json'));p.add_argument('--fetch-public',action='store_true');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    need(not args.output.exists(),'refusing overwrite output')
    manifest=json.loads(args.manifest.read_text());verified=verify_inputs(args.inputs,manifest,args.fetch_public);res=run(args.inputs,manifest);res['input_verification']=verified
    args.output.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:res[k] for k in ('input_verification','phase_totals','prior_totals')},indent=2))

if __name__=='__main__':main()
