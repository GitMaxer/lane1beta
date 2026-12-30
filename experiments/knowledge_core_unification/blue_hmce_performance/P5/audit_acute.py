#!/usr/bin/env python3
"""Independent read-only G4b acute actual router-null audit; no owner import."""
from __future__ import annotations
import argparse,base64,collections,gzip,hashlib,importlib.util,json,math,statistics,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
P4=ROOT/'blue_hmce_performance/P4/audit_p4.py'
P4_PIN='b81ba5e2b0cbc8c40a007d0c624d341a7cbc65e9d470143415a182b1f5e40e2c'
PINS={'run_native.py':'ab09828fdde658a031354511bfb8412e8536752d74ac384cc00cf6d7e04fd384','native_adapter.py':'7394c2fad115375691f9452fc6d22ef92d50a3713980433df780ab5bd871bd52','post_cleanup_adapter.py':'779cd6a479b13c19000f4d6abf493d3e8f1b1a744137c04d1b869b41f0dc1f54','source_panel.py':'e94640c8bc973a95098e34aea8103956eb756a364cf3d2963e1826150b155bfc'}
RUN_PIN='09d08fa0d58a006a12f891958dc760d48c85792f2ee77e890e165cd034a5aff6';ROUTER_PIN='ec1e03ffdfea6152e4f9cf588b0cb831ed24d4898d98df9f52f7ae9e5c649040'
ARMS=('stock','global_adaptive','global_sham','null_adaptive','null_sham');ANGLE=.35

def require(c,m):
    if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
require(sha(P4.read_bytes())==P4_PIN,'pinned independent P4 frame helper')
for n,p in PINS.items():require(sha((ROOT/'blue_hmce_native'/n).read_bytes())==p,'pinned native source '+n)
require(sha((ROOT/'blue_hmce_router_null/run_acute.py').read_bytes())==RUN_PIN and sha((ROOT/'blue_hmce_router_null/router_null.py').read_bytes())==ROUTER_PIN,'frozen G4 source')
sys.path.insert(0,str(ROOT/'blue_hmce_native'))
spec=importlib.util.spec_from_file_location('p4_exact_frame',P4);p4=importlib.util.module_from_spec(spec);spec.loader.exec_module(p4)
arr=p4.arr;cos=p4.cos;vec=p4.vec

def maxerr(a,b):return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
def angle(x,y):
    c=cos(x,y);require(c is not None,'nonzero q');return math.acos(np.clip(c,-1,1))
def close(x,y,tol=2e-6):return maxerr(x,y)<=tol

def certify(base,actual,ctl,router,theta,arm,*,synthetic=False):
    """Independent algebraic certificate, no call to root rotate/frame."""
    q=arr(base);y=arr(actual);R=arr(router);th=arr(theta)
    require(q.shape==y.shape==(64,)and R.ndim==2 and R.shape[1]==64 and th.size==R.shape[0],'64D router/threshold shape')
    norm=float(np.linalg.norm(q));n2=float(np.linalg.norm(y));require(norm>1e-8 and n2>1e-8,'nonzero base and actual')
    F=np.vstack((R,np.roll(R,-1,axis=1)));u,s,v=np.linalg.svd(F,full_matrices=False)
    tol=max(F.shape)*np.finfo(np.float64).eps*max(float(s[0]),1.)
    B=v[s>tol];P=B.T@B;N=np.eye(64)-P;z=q/norm;null=N@z;parallel=P@z;null_energy=float(null@null)
    c=(math.cos(ANGLE)-float(parallel@parallel))/null_energy if null_energy>1e-14 else -2.;aa=angle(q,y);relative_norm=n2/norm-1
    pRq=R@q;pRy=R@y;prq=R@np.roll(q,1);pry=R@np.roll(y,1)
    # Independent identity of duplicated frame construction, not a model effect.
    require(close(F@q,np.r_[pRq,prq],1e-12)and close(F@y,np.r_[pRy,pry],1e-12),'stacked roll identity')
    # Match the producer's direct residual multiplication, not cancellation through
    # subtraction of separate score arrays (both recorded independently below).
    drift=float(np.max(np.abs(F@(y-q))));bound=2e-6*max(1.,norm*float(np.max(np.linalg.norm(F,axis=1))))
    rec=dict(status=ctl.get('status','global_qualified'),angle=aa,norm_before=norm,norm_after=n2,relative_norm_error=relative_norm,
             rank=len(B),null_width=64-len(B),null_energy=null_energy,feasible=bool(-1+1e-10<=c<=1-1e-10 and null_energy>=1e-14),
             actual_Rq_drift=maxerr(pRq,pRy),actual_Rroll_drift=maxerr(prq,pry),combined_drift=drift,max_allowed=bound,
             Rq_before=vec(pRq),Rq_after=vec(pRy),Rroll_before=vec(prq),Rroll_after=vec(pry),
             theta=vec(th.reshape(-1)),router_sha=router['sha256'],theta_sha=theta['sha256'],base_sha=base['sha256'],actual_sha=actual['sha256'])
    if arm.startswith('null_'):
        require(bool(ctl['motor'])and bool(ctl['sham'])==(arm=='null_sham')and abs(ctl['requested_angle']-ANGLE)<1e-12,'null requested matched-dose scope')
        require(ctl['rank']==len(B) and ctl['null_width']==64-len(B)and abs(ctl['null_energy']-null_energy)<1e-10,'independent null certificate geometry')
        if ctl['status']=='qualified':
            require(rec['feasible']and abs(relative_norm)<2e-6 and abs(aa-ANGLE)<2e-6 and drift<=bound,'qualified actual router null/norm/angle')
            require(abs(aa-ctl['actual_angle'])<1e-9 and abs(drift-ctl['max_router_drift'])<1e-10 and abs(bound-ctl['max_allowed_drift'])<1e-10,'reported numeric certificate parity')
            require(abs(norm-ctl['norm_before'])<1e-9 and abs(n2-ctl['norm_after'])<1e-9,'reported norm evidence')
            require(close(F@q,ctl['router_score_before'],1e-10)and close(F@y,ctl['router_score_after'],1e-10),'reported actual router score arrays')
        else:
            require(ctl['status']in ('infeasible_fixed_angle','source_tangent_degenerate','sham_tangent_degenerate','float32_certificate_refused'),'known null abstention')
            require(base['sha256']==actual['sha256']and close(q,y,0.)and ctl['actual_angle']==ctl['max_router_drift']==0.,'abstention must be exact passthrough')
            if ctl['status']=='infeasible_fixed_angle':require(not rec['feasible'],'independent feasibility on abstention')
        rec['qualified']=ctl['status']=='qualified'
    elif arm.startswith('global_'):
        require(abs(relative_norm)<2e-6 and abs(aa-ANGLE)<2e-6 and abs(ctl['actual_angle']-aa)<1e-9,'global fixed matched dose')
        require(abs(ctl['norm_before']-norm)<1e-9 and abs(ctl['norm_after']-n2)<1e-9,'global reported norm evidence');rec['qualified']=True
    else:
        require(base['sha256']==actual['sha256'],'stock exact source drive');rec['qualified']=False;rec['status']='stock'
    return rec

def tangent(q,y,R=None):
    z=q/np.linalg.norm(q);o=y/np.linalg.norm(y)
    if R is None:t=o-float(o@z)*z
    else:
        F=np.vstack((R,np.roll(R,-1,axis=1)));_,s,v=np.linalg.svd(F,full_matrices=False);tol=max(F.shape)*np.finfo(float).eps*max(float(s[0]),1.);B=v[s>tol];N=np.eye(64)-B.T@B;n=N@z;t=N@o;t-=float(t@n)/float(n@n)*n
    return t/np.linalg.norm(t)if np.linalg.norm(t)>1e-10 else None

def read_score(rank):
    b=base64.b64decode(rank['score_f32_b64'],validate=True);require(sha(b)==rank['score_f32_sha256'],'full-vocab score raw SHA')
    x=np.frombuffer(b,dtype='<f4');require(x.shape==(50257,)and rank['full_vocabulary_count']==50257 and np.isfinite(x).all(),'actual 50257 finite scores')
    if rank['eventful']:require(int(x.argmax())==rank['winner'],'actual native score argmax')
    return x.astype(np.float64)
def one(events,stage):
    z=[e for e in events if e['stage']==stage];require(len(z)==1,'one actual '+stage);return z[0]
def exact_arr(a,b,m):
    require(a['sha256']==b['sha256']and np.array_equal(arr(a),arr(b)),m)

def panel(r,source,trained):
    arm=r['arm'];require(arm in ARMS and r['tag']=='acute','acute arm/source')
    expected_mode='stock'if arm=='stock'else 'post_sham'if arm.endswith('sham')else 'post_adaptive';require(r['mode']==expected_mode,'acute mode seam')
    require(r['owner_after']==trained['owner']and r['W_after']==trained['W'],'same trained row owner and W')
    events=r['events'];geometry=r['geometry'];bg=one(geometry,'hmce_begin');sg=one(geometry,'hmce_selected');sel=one(events,'selected_query');prep=one(events,'preparation');raw=one(events,'raw_query')
    require(bg['source']==sg['source']==r['key']and bg['raw_sha']==source['raw_sha']and sha(raw['prompt'].encode())==source['raw_sha']and bg['grammar_parsed'],'literal actual source inventory/grammar')
    exact_arr(sg['selected_query'],sel['q'],'actual returned q observer join');exact_arr(prep['q'],sel['q'],'actual preparation q observer join')
    require(sg['indices']==sel['indices']and sg['resonances']==sel['resonances'],'actual selected CA3 row provenance')
    gcl=[x for x in geometry if x['stage']=='hmce_cleanup'];ncl=[x for x in events if x['stage']=='ca3_cleanup'];require(len(gcl)==len(ncl)==sg['cleanup_calls']and bool(gcl),'actual CA3 cleanup count')
    clean=[]
    for a,b in zip(gcl,ncl):
        exact_arr(a['raw'],a['actual'],'post seam must leave actual cleanup unchanged');exact_arr(a['raw'],b['q'],'actual cleanup q join');exact_arr(a['selected'],b['pole'],'actual cleanup pole join')
        require(a['top_index']==b['top_index']and a['no_match']==b['no_match'],'actual cleanup index/no-match')
        clean.append(dict(raw=a['raw']['sha256'],actual=a['actual']['sha256'],selected=a['selected']['sha256'],top_index=a['top_index'],resonance=a['resonance'],no_match=a['no_match']))
    if arm=='stock':
        require(not sg.get('post_transport')and bg['geometry']is None,'stock no post geometry');base=actual=sel['q'];ctl={};R=trained['router'];theta=trained['theta']
    else:
        post=sg['post_transport'];require(post['status']=='source_post_transport' and post['native_indices']==sg['indices'] and post['resonances']==sg['resonances'],'actual post cleanup source selected row')
        base=post['base'];actual=post['actual'];ctl=post['control'];require(ctl['direction_source']=='literal_both_participants','source-only post cue')
        exact_arr(actual,sel['q'],'real returned post q');require(len(sel['poles'])==len(prep['poles'])==1,'one actual stock pole before post')
        exact_arr(actual,sel['poles'][0],'actual returned pole');exact_arr(actual,prep['poles'][0],'actual physical prep pole')
        exact_arr(ctl['transport_direction'],bg['geometry']['joint_direction'],'actual source direction')
        R=ctl['router']if arm.startswith('null_')else trained['router'];theta=ctl['theta']if arm.startswith('null_')else trained['theta']
    cert=certify(base,actual,ctl,R,theta,arm);cert['live_router_equals_trained']=R['sha256']==trained['router']['sha256'];cert['live_theta_equals_trained']=theta['sha256']==trained['theta']['sha256'];cert['live_capture']=arm.startswith('null_')
    Rv=arr(R);tv=arr(theta).reshape(-1);frame_raw=[e for e in events if e['stage']=='physical'];fs=[]
    for f in frame_raw:
        z=p4.frame(f);x=arr(f['input']);u=arr(f['router']).reshape(-1);z['conditional_Rx']=vec(Rv@x-tv);z['conditional_R_router_input']=vec(Rv@u-tv);z['input_vec']=vec(x);z['router_vec']=vec(u);fs.append(z)
    ticks=[f['tick']for f in fs];require(ticks==list(range(trained['tick']+1,trained['tick']+1+len(fs)))and r['actual']['physical_ticks']==len(fs),'actual same trained clock and contiguous physical ticks')
    pre=[f for f in fs if f['prep']];de=[f for f in fs if not f['prep']and f['position']==0];require(bool(pre)and bool(de),'native prep/first decoder frames')
    first=[x for x in r['receipts']if x['position']==0];require(len(first)==1,'actual first decoder receipt');first=first[0]
    require([f['tick']for f in de]==first['physical_frame_ticks'],'actual first decoder physical ticks')
    ini=[f for f in de if f['tick']in first['windows'][0]['frame_ticks']];require([f['tick']for f in ini]==first['windows'][0]['frame_ticks'],'actual first initial window')
    first_rank=[x for x in r['ranks']if x['position']==0];require(len(first_rank)==1,'actual first full score');rank=first_rank[0];require(bool(rank['eventful'])==bool(first['eventful']),'first event receipt agreement')
    scores=[];components=[]
    for rk in r['ranks']:
        pos=rk['position'];sc=read_score(rk);scores.append(dict(position=pos,score_sha=rk['score_f32_sha256'],feature_sha=rk['feature_sha256'],eventful=bool(rk['eventful']),winner=rk['winner']if rk['eventful']else None,score_norm=float(np.linalg.norm(sc)),score=sc))
        c=[x for x in events if x['stage']=='decoder_component'and x['pos']==pos]
        if c:
            require(len(c)==1,'one decoder component per position');c=c[0];rd=arr(c['read']);present=arr(c['presented']);cq=arr(c['q']);components.append(dict(position=pos,read_sha=c['read']['sha256'],read_norm=float(np.linalg.norm(rd)),read=vec(rd),presented_sha=c['presented']['sha256'],presented=vec(present),q_sha=c['q']['sha256'],q=vec(cq)))
    q=arr(actual);nq=q/np.linalg.norm(q);p0=np.asarray(pre[0]['input_vec']);pn=np.asarray(pre[-1]['input_vec'])
    precheck=dict(first_input_vs_normalized_returned_cos=cos(p0,nq),last_input_vs_normalized_roll_cos=cos(pn,np.roll(nq,1)),first_abs_error=maxerr(p0,nq),last_abs_error=maxerr(pn,np.roll(nq,1)))
    require(len(pre)==2 and precheck['first_abs_error']<2e-6 and precheck['last_abs_error']<2e-6,'actual two physical prefill cues from returned q and roll(q,1)')
    return dict(arm=arm,key=r['key'],split=r['split'],owner=r['owner_after'],W=r['W_after'],base=vec(arr(base)),returned=vec(q),raw=vec(arr(raw['vector'])),cleanup_raw=vec(arr(gcl[0]['raw'])),indices=sg['indices'],resonances=sg['resonances'],clean=clean,certificate=cert,
                prep_input_check=precheck,frames=fs,prep=p4.agg(pre),initial=p4.agg(ini),decoder=p4.agg(de),first_eventful=bool(first['eventful']),
                first_status=first['status'],first_windows=len(first['windows']),first_ticks=len(de),full_rollout_ticks=len(fs),exact=r['exact'],learned_eos=bool(r['actual']['learned_eos']),immediate_eos=bool(r['actual']['immediate_eos']),scores=scores,components=components)

def source_inventory(start):
    d={}
    for r in start['cases']:
        raw=r['prompt'].encode();require(sha(raw)==r['raw_sha'],'actual source case hash');f=p4.s.parse(raw);require(f is not None,'frozen source grammar')
        d[r['key']]=dict(raw_sha=r['raw_sha'],ids=tuple(p.identity.resolve(raw).decode()for p in f.participants),query=f.query_marker.resolve(raw).decode(),context=f.situation.resolve(raw).decode(),split=r['split'],template=f.template,phase=r['phase'])
    return d

def prefix_read(path):
    # Snapshot exact file prefix size before streaming; never claim an incomplete line.
    size=path.stat().st_size;consumed=0;h=hashlib.sha256();count=0
    with path.open('rb')as f:
        while consumed<size:
            line=f.readline(size-consumed)
            if not line.endswith(b'\n'):break
            consumed+=len(line);h.update(line);count+=1
            yield json.loads(line),None
    yield None,dict(initial_size=size,complete_prefix_bytes=consumed,complete_prefix_sha256=h.hexdigest(),complete_lines=count,trailing_partial_bytes=size-consumed)

def load(path,expected_n=16,strict_seed=True):
    start=trained=None;terminal=None;rows=collections.defaultdict(dict);complete=[];dose=[];stage_counts=collections.Counter();excluded=[];info=None
    for r,prefix in prefix_read(path):
        if r is None:info=prefix;break
        st=r['stage'];stage_counts[st]+=1
        if st=='start':
            require(start is None,'single acute start');start=r;require(tuple(r['arms'])==ARMS and r['pins']==PINS,'actual acute arms and donor pins')
            if strict_seed:require(r['seed']==3451,'fresh prereg seed')
            inv=source_inventory(r);require(len(r['eval_inventory'])==expected_n and len(set(r['eval_inventory']))==expected_n and all(k in inv for k in r['eval_inventory']),'declared eval source inventory')
        elif st=='dose_summary':dose.append({k:r[k]for k in ('mode','wave','physical_ticks','lessons','scored')})
        elif st=='trained_state':
            require(start is not None and trained is None and r['tick']==320 and len(dose)==1 and dose[0]['mode']=='stock'and dose[0]['physical_ticks']==320 and dose[0]['lessons']==32,'one actual stock train wave only');trained=r;arr(r['router']);arr(r['theta'])
        elif st=='panel'and r.get('tag')=='acute':
            require(trained is not None and r['arm'] not in complete and r['key']in start['eval_inventory']and r['key']not in rows[r['arm']],'actual acute source inventory')
            rows[r['arm']][r['key']]=panel(r,inv[r['key']],trained)
        elif st=='arm_terminal':
            require(trained is not None and r['arm']==ARMS[len(complete)]and set(rows[r['arm']])==set(start['eval_inventory']),'only complete source panel arm')
            require(r['owner']==trained['owner']and r['W']==trained['W']and r['tick']==trained['tick'],'completed arm exact trained owner/W/tick restore');complete.append(r['arm'])
        elif st=='terminal':
            require(r['status']=='COMPLETE'and r['train_ticks']==320 and complete==list(ARMS)and r['owner']==trained['owner']and r['W']==trained['W'],'complete acute terminal same trained owner');terminal=r['status']
    require(start is not None and info is not None,'acute start and prefix')
    excluded=[dict(arm=k,n=len(v))for k,v in rows.items()if k not in complete]
    return dict(synthetic_fixture=not strict_seed,prefix=info,complete=complete,excluded=excluded,terminal=terminal,rows={k:rows[k]for k in complete},inventory=inv,start=start,trained=trained,dose=dose,stage_counts=dict(stage_counts))

def aggregate(ds):return p4.medmap(ds)
def frame_pairs(a,b):
    # Explicit same phase/decoder position and ordinal; never align unmatched recovery ticks across source.
    def index(r):
        c=collections.Counter();o={}
        for f in r['frames']:
            k='prep' if f['prep']else 'decode'+str(f['position']);c[k]+=1;o[(k,c[k])]=f
        return o
    ai,bi=index(a),index(b);out=[]
    for key in sorted(set(ai)&set(bi)):
        x,y=ai[key],bi[key];A=set(x['active']);B=set(y['active']);out.append(dict(phase=key[0],ordinal=key[1],same_route=A==B,jaccard=len(A&B)/len(A|B),gate_l1=sum(abs(v-w)for v,w in zip(x['gate'],y['gate'])),
            input_cos=cos(np.asarray(x['input_vec']),np.asarray(y['input_vec'])),router_input_cos=cos(np.asarray(x['router_vec']),np.asarray(y['router_vec'])),conditional_Rx_drift=maxerr(x['conditional_Rx'],y['conditional_Rx']),conditional_R_router_input_drift=maxerr(x['conditional_R_router_input'],y['conditional_R_router_input']),spike_delta=sum(y['spikes'])-sum(x['spikes'])))
    return dict(aligned=out,stock_only=len(set(ai)-set(bi)),candidate_only=len(set(bi)-set(ai)))

def paired(a,b):
    require(a['key']==b['key']and a['owner']==b['owner']and a['W']==b['W'],'same matched owner/source/W')
    require(a['certificate']['base_sha']==b['certificate']['base_sha'] and a['base']==b['base'] and a['indices']==b['indices'] and a['resonances']==b['resonances'] and a['clean']==b['clean'],'post seam exact stock native cleanup/selection/base parity')
    sc0=a['scores'][0];sc1=b['scores'][0];rc0=next((x for x in a['components']if x['position']==0),None);rc1=next((x for x in b['components']if x['position']==0),None)
    rd=dict(first_score_same=sc0['score_sha']==sc1['score_sha'],first_score_delta_l2=float(np.linalg.norm(sc0['score']-sc1['score'])),first_score_delta_max=maxerr(sc0['score'],sc1['score']),
            both_eventful=a['first_eventful']and b['first_eventful'],stock_eventful=a['first_eventful'],candidate_eventful=b['first_eventful'],
            first_read_same=rc0['read_sha']==rc1['read_sha']if rc0 and rc1 else None,first_read_cos=cos(np.asarray(rc0['read']),np.asarray(rc1['read']))if rc0 and rc1 else None,
            first_read_norm_stock=rc0['read_norm']if rc0 else None,first_read_norm_candidate=rc1['read_norm']if rc1 else None,
            same_base=True,returned_cos=cos(np.asarray(a['returned']),np.asarray(b['returned'])),tick_delta=b['full_rollout_ticks']-a['full_rollout_ticks'],initial_spike_delta=b['initial']['total_spikes']-a['initial']['total_spikes'],qualified=b['certificate']['qualified'])
    return dict(key=a['key'],**rd,physical=frame_pairs(a,b))

def role_pairs(d):
    inv=d['inventory'];groups=collections.defaultdict(list)
    for k in d['start']['eval_inventory']:
        z=inv[k];groups[(tuple(sorted(z['ids'])),z['query'],z['context'],z['split'],z['template'],z['phase'])].append(k)
    out=[]
    for ks in groups.values():
        require(len(ks)==2 and tuple(reversed(inv[ks[0]]['ids']))==tuple(inv[ks[1]]['ids']),'literal opposite participant orientations')
        x={'sources':ks,'split':inv[ks[0]]['split']}
        for m,rows in d['rows'].items():
            a,b=[rows[k]for k in ks];p0=np.asarray(a['frames'][0]['input_vec']);p1=np.asarray(b['frames'][0]['input_vec']);raw=cos(np.asarray(a['raw']),np.asarray(b['raw']));base=cos(np.asarray(a['base']),np.asarray(b['base']));returned=cos(np.asarray(a['returned']),np.asarray(b['returned']));physical=cos(p0,p1)
            x[m]=dict(raw_cos=raw,cleanup_raw_cos=cos(np.asarray(a['cleanup_raw']),np.asarray(b['cleanup_raw'])),base_cos=base,returned_cos=returned,physical_first_cos=physical,both_eventful=a['first_eventful']and b['first_eventful'],qualified_both=a['certificate']['qualified']and b['certificate']['qualified'])
        out.append(x)
    return out

def summarize(d):
    result=dict(prefix=d['prefix'],completed=d['complete'],incomplete_rows_excluded=d['excluded'],terminal=d['terminal'],training=d['dose'],source_stage_counts=d['stage_counts'],
                genuine_native=not d['synthetic_fixture'],scope='independent actual receipt audit, no new physical ticks, no GPU/energy, no learning claim; static R conditional only',
                exact_stock_selected_parity={},per_arm={},paired_stock={},role_pairs=[],role_summary={},matched_family_tangent={})
    for m,rows in d['rows'].items():
        rs=list(rows.values());cs=[x['certificate']for x in rs];result['per_arm'][m]=dict(n=len(rs),certificate_status=dict(collections.Counter(x['status']for x in cs)),qualified=sum(x['qualified']for x in cs),first_eventful=sum(x['first_eventful']for x in rs),exact=sum(x['exact']is True for x in rs),learned_eos_native_flag=sum(x['learned_eos']for x in rs),immediate_eos=sum(x['immediate_eos']for x in rs),physical_ticks=sum(x['full_rollout_ticks']for x in rs),
            live_router_equal=sum(x['live_router_equals_trained']for x in cs)if m.startswith('null_')else None,live_theta_equal=sum(x['live_theta_equals_trained']for x in cs)if m.startswith('null_')else None,
            certificate_metrics=aggregate([{k:x[k]for k in ('angle','relative_norm_error','rank','null_energy','actual_Rq_drift','actual_Rroll_drift','combined_drift','max_allowed')}for x in cs]),
            prep_inputs=aggregate([x['prep_input_check']for x in rs]),zone_summary={z:{k:np.sum([r[z][k]for r in rs],axis=0).tolist()for k in ('ticks','active_ticks_by_zone','gate_by_zone','spikes_by_zone','winner_counts','final_counts')}for z in ('prep','initial','decoder')})
        if m=='stock' or 'stock'not in d['rows']:continue
        pp=[paired(d['rows']['stock'][k],rows[k])for k in sorted(rows)];result['exact_stock_selected_parity'][m]=len(pp)
        cohorts={n:[x for x in pp if condition(x)]for n,condition in (('all',lambda x:True),('qualified',lambda x:x['qualified']),('stock_event_loss',lambda x:x['stock_eventful']and not x['candidate_eventful']),('stock_event_gain',lambda x:not x['stock_eventful']and x['candidate_eventful']))}
        summaries={}
        for k,ps in cohorts.items():
            if not ps:continue
            ph={}
            for phase in ('prep','decode0','decode1'):
                fs=[f for p in ps for f in p['physical']['aligned']if f['phase']==phase]
                if fs:ph[phase]=dict(paired_ticks=len(fs),same_route=sum(f['same_route']for f in fs),metrics=aggregate([{a:b for a,b in f.items()if a not in ('phase','ordinal','same_route')}for f in fs]))
            summaries[k]=dict(n=len(ps),same_score=sum(x['first_score_same']for x in ps),same_read=sum(x['first_read_same']is True for x in ps),eventful_both=sum(x['both_eventful']for x in ps),aligned=ph,metrics=aggregate([{a:b for a,b in x.items()if a in ('first_score_delta_l2','first_score_delta_max','first_read_cos','first_read_norm_stock','first_read_norm_candidate','returned_cos','tick_delta','initial_spike_delta')}for x in ps]))
        result['paired_stock'][m]=dict(summary=summaries,rows=pp)
    if d['complete']:
        rp=role_pairs(d);result['role_pairs']=rp
        for m in d['complete']:
            result['role_summary'][m]=dict(n=len(rp),**{k:dict(below_985=sum(x[m][k]<.985 for x in rp),median=statistics.median(x[m][k]for x in rp))for k in ('raw_cos','cleanup_raw_cos','base_cos','returned_cos','physical_first_cos')},both_eventful=sum(x[m]['both_eventful']for x in rp),qualified_both=sum(x[m]['qualified_both']for x in rp))
    for fam in ('global','null'):
        a,b=fam+'_adaptive',fam+'_sham'
        if a not in d['rows']or b not in d['rows']:continue
        vals=[]
        for k,x in d['rows'][a].items():
            y=d['rows'][b][k];require(x['base']==y['base'],'family matched base')
            if not(x['certificate']['qualified']and y['certificate']['qualified']):continue
            q=np.asarray(x['base']);R=arr(d['trained']['router'])if fam=='null'else None
            # Only static trained R used if actual captured live matrix stayed equal.
            if fam=='null'and not(x['certificate']['live_router_equals_trained']and y['certificate']['live_router_equals_trained']):continue
            ta=tangent(q,np.asarray(x['returned']),R);tb=tangent(q,np.asarray(y['returned']),R);require(ta is not None and tb is not None,'matched nondegenerate tangents');v=float(ta@tb);require(abs(v)<2e-6,'orthogonal matched sham tangent actual output');vals.append(dict(key=k,cos=v))
        result['matched_family_tangent'][fam]=dict(n=len(vals),values=vals)
    # Optional compact per-row evidence, exclude enormous full score arrays (hashes preserved).
    result['rows']={m:[dict(r,scores=[{k:v for k,v in s.items()if k!='score'}for s in r['scores']])for r in rows.values()]for m,rows in d['rows'].items()}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=load(a.input);r=summarize(d)
    raw=json.dumps(r,separators=(',',':'),allow_nan=False).encode()
    if a.out.suffix=='.gz':
        with open(a.out,'wb')as f:
            with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as g:g.write(raw)
    else:a.out.write_bytes(raw)
    summary={k:v for k,v in r.items()if k!='rows'};a.out.with_name('summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print('completed',r['completed'],'prefix',r['prefix'],'excluded',r['incomplete_rows_excluded'])
    for k,v in r['per_arm'].items():print(k,'qualified',v['qualified'],'eventful',v['first_eventful'],'exact',v['exact'],'ticks',v['physical_ticks'],'role',r['role_summary'][k])
if __name__=='__main__':main()
