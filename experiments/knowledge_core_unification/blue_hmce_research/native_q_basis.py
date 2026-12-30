#!/usr/bin/env python3
"""R8 archived actual native 64D pre-CA3 q; source-only paired factor audit.

No owner import/creation. No teacher response, answer token, score, or W-read.
"""
from __future__ import annotations
import argparse,base64,gzip,hashlib,json,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from benchmark import require,sha,to_json,gzip_lines,fsha
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'blue_hmce_engineering'));sys.path.insert(0,str(HERE.parent/'blue_hmce_native'))
import source_panel as v1
import crossed_panel as v4
MIN_MAG=.02;MIN_MED=.03;MIN_FRAC=.8;MIN_PAIRS=4;MIN_GROUPS=2;MAX_RANK=2;MIN_ALIGN=.5;MIN_GROUP_ALIGN=.35;MIN_RANDOM_GAIN=.2;MAX_NUISANCE_RATIO=.5;MIN_SIGN=.3
SPLITS=('fit','cal','heldout')

def unit(x):
    a=np.asarray(x,float);n=float(np.linalg.norm(a));require(np.isfinite(n)and n>1e-12,'nonzero observed native q');return a/n

def tensor(r):
    b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(r['dtype']))
    require(list(r['shape'])==[64] and a.shape==(64,)and a.dtype.kind=='f' and a.dtype.itemsize==4 and np.isfinite(a).all()and sha(b)==r['sha256'],'exact native q64 receipt')
    return a.copy()

def factors(raw):
    f=v4.parse(raw)
    if f is not None:
        vals={x.name:x.value(raw)for x in v4.factors(raw)}
        return 'v4',vals
    f=v1.parse(raw)
    if f is None:return None,None
    p=tuple(sorted(f.participants,key=lambda x:x.identity.resolve(raw)));g=tuple(x.identity.resolve(raw).decode()for x in p)
    q=f.query_marker.resolve(raw).decode();role='sender'if q in ('Who sent','sender')else'recipient'if q in ('Who received','recipient')else None
    require(role is not None,'exact archived V1 query role')
    vals={'identity_set':g,'orientation':tuple(g.index(x.identity.resolve(raw).decode())for x in f.participants),'syntax_context':(f.template,f.situation.resolve(raw).decode()),'query':(role,),'quantitative':tuple(x.measurement.resolve(raw).decode()for x in p),'categorical':tuple(y.resolve(raw).decode()for x in p for y in (x.kind,x.texture)),'facet':('badge'if b'badge color'in f.question.resolve(raw)else'identity',)}
    return 'v1',vals

def source_record(case):
    key=case.get('key',case.get('source',case.get('source_id')));raw=case.get('raw',case.get('prompt')).encode('utf-8','strict')
    require(sha(raw)==case['raw_sha'],'archive source SHA');schema,vals=factors(raw)
    if vals is None:return None
    return dict(key=key,raw=raw.decode(),raw_sha=sha(raw),split=case.get('source_split',case.get('split')),phase=case.get('phase'),schema=schema,factors=vals)

def eligible(name,x):
    tag=x.get('tag');mode=x.get('mode');arm=x.get('arm')
    if name=='C1':return arm=='stock_stock'and mode=='stock'and tag in ('pre-A','post-A')
    if name=='G4':return arm=='stock'and mode=='stock'and tag=='acute'
    if name=='A1_O1':return mode=='stock'and tag=='angle-stock'
    if name=='G2':return arm=='stock'and tag in ('pre','post')
    if name=='V4_3461':return arm=='stock'and mode=='stock'and tag=='pre-first'
    raise ValueError(name)

def extract(name,path):
    rows=[];terminals=[];digest=hashlib.sha256();count=0;bad=Counter()
    with Path(path).open('rb')as f:
        line=f.readline();digest.update(line);start=json.loads(line);require(start['stage']=='start','archive start');cases={}
        for case in start.get('cases',start.get('sources',[])):
            s=source_record(case)
            if s:cases[s['key']]=s
        for n,line in enumerate(f,2):
            digest.update(line);count=n
            # Only these rows are relevant; never decode teach/update/score rows.
            if b'"stage":"arm_terminal"'in line or b'"stage":"arm_restored"'in line or b'"stage":"terminal"'in line:
                x=json.loads(line);terminals.append({k:x.get(k)for k in ('stage','status','arm','mode','owner','W','clock')});continue
            if b'"stage":"panel"'not in line and b'"stage": "panel"'not in line:continue
            x=json.loads(line)
            if not eligible(name,x):continue
            key=x['key']
            if key not in cases:bad['non_literal_or_missing_source']+=1;continue
            s=cases[key];rs=next((e['vector']for e in x.get('events',[])if e['stage']=='raw_query'),None);qs=next((e['q']for e in x.get('events',[])if e['stage']=='ca3_cleanup'),None)
            if rs is None or qs is None:bad['unavailable_q']+=1;continue
            rawq=tensor(rs);q=tensor(qs)
            g=next((e for e in x.get('geometry',[])if e.get('stage')=='hmce_cleanup'and e.get('ordinal')==1),None)
            if g:
                require(np.array_equal(tensor(g['actual']),q)and np.array_equal(tensor(g['raw']),q),'stock actual native pre-CA3 equality')
            require(x.get('owner_after')and x.get('W_after'),'exact checkpoint owner/W receipt')
            row=dict(dataset=name,seed=start['seed'],tag=x.get('tag'),owner=x['owner_after'],W=x['W_after'],source=s,archive_name=Path(path).name,archive_line=n,archive_line_sha=sha(line),raw_query=rs,pre_ca3_q=qs,stock_wrapper_q_equal=bool(g is not None))
            rows.append(row)
    require(rows,'no actual archived literal q')
    if name=='V4_3461':
        require(any(x['stage']=='arm_terminal'and x['mode']=='stock'and x['status']=='COMPLETE'for x in terminals) and any(x['stage']=='arm_restored'and x['mode']=='stock'and x['owner']==start['owner']and x['W']==start['W']and x['clock']==0 for x in terminals) and len(rows)==len(cases)==120,'independently verified immutable stock block and exact pristine restore')
    elif name in ('C1','A1_O1'):
        require(any(x['stage']=='terminal'and x['status']in ('COMPLETE','READ_ONLY_COMPLETE')for x in terminals),'completed archive terminal')
    else:
        require(any(x['stage']=='arm_terminal'and x['arm']=='stock'and x['status']in (None,'COMPLETE')for x in terminals),'complete stock prefix')
    return rows,dict(dataset=name,archive_name=Path(path).name,archive_sha=digest.hexdigest(),line_count=count,selected=len(rows),unavailable=dict(bad),terminals=terminals,source_schema_counts=dict(Counter(r['source']['schema']for r in rows)))

def canonical(x):return to_json(x)
def group(s):return canonical(s['factors']['identity_set'])
def pairs(rows,axis):
    """Exact one factor changes, greedy source-disjoint pairs per group."""
    candidates=[]
    for i,a in enumerate(rows):
        av=a['source']['factors'];ga=group(a['source'])
        for b in rows[i+1:]:
            bv=b['source']['factors']
            if ga!=group(b['source'])or set(av)!=set(bv)or [k for k in av if av[k]!=bv[k]]!=[axis]:continue
            p,q=(a,b)if canonical(av[axis])<canonical(bv[axis])else(b,a)
            candidates.append((ga,p,q))
    selected=[];used=set()
    for ga,p,q in sorted(candidates,key=lambda x:(x[0],x[1]['source']['key'],x[2]['source']['key'])):
        a,b=p['source']['key'],q['source']['key']
        if a in used or b in used:continue
        used.update((a,b));selected.append((ga,p,q))
    return selected,len(candidates)

def stats(x):
    if not len(x):return None
    a=np.array(x,float);return dict(n=len(a),minimum=float(a.min()),median=float(np.median(a)),mean=float(np.mean(a)),maximum=float(a.max()))
def deltas(pp,view):
    out=[]
    for ga,a,b in pp:
        x=tensor(a[view]);y=tensor(b[view]);d=unit(y)-unit(x);out.append((ga,d,dict(group=ga,first=a['source']['key'],second=b['source']['key'],first_sha=a[view]['sha256'],second_sha=b[view]['sha256'],delta_norm=float(np.linalg.norm(d)),raw_delta_norm=float(np.linalg.norm(y.astype(float)-x.astype(float))),cos=float(unit(x)@unit(y)),delta64_f64_b64=base64.b64encode(np.asarray(d,dtype='<f8').tobytes()).decode(),delta_sha=fsha(d))))
    return out

def metrics(dd,Q=None,R=None):
    if not dd:return {'n':0,'groups':0}
    norms=[d[2]['delta_norm']for d in dd];out={'n':len(dd),'groups':len({d[0]for d in dd}),'unit_delta':stats(norms),'raw_delta':stats([d[2]['raw_delta_norm']for d in dd]),'cos':stats([d[2]['cos']for d in dd]),'fraction_above_floor':float(np.mean(np.asarray(norms)>=MIN_MAG)),'merge_above_985':sum(d[2]['cos']>=.985 for d in dd)}
    if Q is not None:
        def energy(d,M):return float(np.linalg.norm(M.T@d)**2/max(float(d@d),1e-30))
        vals=[energy(d[1],Q)for d in dd];rnd=[energy(d[1],R)for d in dd];per=defaultdict(list)
        for d,e in zip(dd,vals):per[d[0]].append(e)
        out.update(projection=stats(vals),random_projection=stats(rnd),group_median={k:float(np.median(v))for k,v in per.items()})
    return out

def balanced(dd):
    z=defaultdict(list)
    for g,d,_ in dd:z[g].append(d)
    return np.stack([np.mean(z[g],axis=0)for g in sorted(z)])if z else np.empty((0,64))
def mat_receipt(x):
    a=np.asarray(x,dtype='<f8');return dict(shape=list(a.shape),sha=fsha(a),b64=base64.b64encode(a.tobytes()).decode())
def coverage(m):
    return m['n']>=MIN_PAIRS and m['groups']>=MIN_GROUPS
def magnitude(m):
    return coverage(m) and m['unit_delta']['median']>=MIN_MED and m['fraction_above_floor']>=MIN_FRAC

def audit(rows,archive):
    cohorts=defaultdict(list)
    for r in rows:cohorts[(r['dataset'],r['seed'],r['tag'],r['owner'],r['W'],r['source']['phase'],r['source']['schema'])].append(r)
    result=[];allpairs=[]
    for k,rr in sorted(cohorts.items()):
        cid=sha(to_json(k).encode())[:20];require(len({r['source']['key']for r in rr})==len(rr),'unique source per owner checkpoint')
        by=defaultdict(list)
        for r in rr:by[r['source']['split']].append(r)
        groups={s:{group(r['source'])for r in vv}for s,vv in by.items()};disjoint=all(not(groups.get(a,set())&groups.get(b,set()))for a,b in (('fit','cal'),('fit','heldout'),('cal','heldout')))
        axes=tuple(sorted(a for a in rr[0]['source']['factors']if a!='identity_set'));panels={}
        for view in ('raw_query','pre_ca3_q'):
            dd={};data={}
            for s,vv in sorted(by.items()):
                dd[s]={};data[s]={}
                for axis in axes:
                    pp,n=pairs(vv,axis);ds=deltas(pp,view);dd[s][axis]=ds;data[s][axis]=metrics(ds);data[s][axis]['candidate_pairs']=n
                    for _,_,d in ds:allpairs.append({'cohort':cid,'view':view,'split':s,'axis':axis,**d})
            # Orientation basis and query axis separately. Temporal path absent in V1/V4.
            trials={}
            for axis in ('orientation','query'):
                fit=dd.get('fit',{}).get(axis,[]);cal=dd.get('cal',{}).get(axis,[]);held=dd.get('heldout',{}).get(axis,[])
                F,C,H=map(metrics,(fit,cal,held));reasons=[];trial=dict(fit=F,cal=C,heldout=H,qualified=False)
                if not disjoint:reasons.append('FIT/CAL/HELD group overlap')
                if not all(map(coverage,(F,C,H))):reasons.append('insufficient independent group/disjoint pair coverage')
                if reasons:trial['reasons']=reasons;trials[axis]=trial;continue
                B=balanced(fit);_,sv,Vt=np.linalg.svd(B,full_matrices=False);rank=min(MAX_RANK,int(np.sum((sv>=MIN_MAG)&(sv>=.2*sv[0]))))if len(sv)else 0;trial['fit_singular_values']=sv.tolist();trial['rank']=rank
                if not magnitude(F):reasons.append('FIT magnitude floor')
                if not magnitude(C):reasons.append('CAL magnitude floor')
                if rank==0:reasons.append('zero qualified FIT rank')
                if rank:
                    Q=Vt[:rank].T;g=np.random.default_rng(int.from_bytes(hashlib.sha256(to_json([cid,view,axis,'random-basis']).encode()).digest()[:16],'little'));R,_=np.linalg.qr(g.normal(size=(64,rank)))
                    C=metrics(cal,Q,R);H=metrics(held,Q,R);F=metrics(fit,Q,R);trial.update(fit=F,cal=C,heldout=H,basis=mat_receipt(Q),random_basis=mat_receipt(R))
                    med=C['projection']['median'];rnd=C['random_projection']['median']
                    if med<MIN_ALIGN or min(C['group_median'].values())<MIN_GROUP_ALIGN:reasons.append('CAL insufficient subspace alignment')
                    if med-rnd<MIN_RANDOM_GAIN:reasons.append('CAL random basis gap')
                    nuisance={}
                    for other in axes:
                        if other==axis:continue
                        n=metrics(dd['cal'][other],Q,R);nuisance[other]=n
                        if not coverage(n):reasons.append('CAL nuisance coverage:'+other)
                        elif n['projection']['median']>MAX_NUISANCE_RATIO*med:reasons.append('CAL nonselective:'+other)
                    trial['nuisance']=nuisance
                    a=np.mean(B,axis=0);b=np.mean(balanced(cal),axis=0);signed=float(unit(a)@unit(b))if np.linalg.norm(a)>1e-12 and np.linalg.norm(b)>1e-12 else 0.;trial['cal_signed_mean_cos']=signed;trial['direction_qualified']=bool(not reasons and signed>=MIN_SIGN)
                trial['qualified']=not reasons;trial['reasons']=reasons;trials[axis]=trial
            panels[view]=dict(splits=data,trials=trials)
        result.append(dict(cohort=cid,dataset=k[0],seed=k[1],tag=k[2],owner=k[3],W=k[4],phase=k[5],schema=k[6],rows=len(rr),split_counts={s:len(v)for s,v in by.items()},groups={s:sorted(g)for s,g in groups.items()},group_disjoint=disjoint,raw_vs_actual_q_exact=sum(r['raw_query']['sha256']==r['pre_ca3_q']['sha256']for r in rr),path_axis='ABSENT: no independently crossed chronological multi-event witness',panels=panels))
    return {'cohorts':result,'archives':archive,'source_rows':len(rows),'pair_receipts':len(allpairs),'claim_boundary':'archived native input geometry only, no owner, no role/path inference or behavior; no true independent temporal path in V1/V4'},allpairs

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',nargs=2,action='append',default=[],metavar=('COHORT','PATH'));p.add_argument('--receipts',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    if a.receipts:
        with gzip.open(a.receipts,'rt')as f:rows=[json.loads(l)for l in f];archive=[]
        # Revalidate raw exact factor and tensor bytes.
        for r in rows:
            s=r['source'];raw=s['raw'].encode();schema,vals=factors(raw);require(sha(raw)==s['raw_sha']and schema==s['schema']and canonical(vals)==canonical(s['factors']),'source factor replay');tensor(r['raw_query']);tensor(r['pre_ca3_q'])
    else:
        rows=[];archive=[]
        for name,path in a.archive:
            r,s=extract(name,path);rows.extend(r);archive.append(s);print(name,len(r),flush=True)
    rep,pp=audit(rows,archive);gzip_lines(a.out/'source_q_receipts.jsonl.gz',rows);gzip_lines(a.out/'paired_deltas.jsonl.gz',pp);(a.out/'report.json').write_text(to_json(rep)+'\n');print('cohorts',len(rep['cohorts']),'sources',len(rows),'pairs',len(pp),flush=True)
if __name__=='__main__':main()
