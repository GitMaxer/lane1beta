"""GEO33 explicit positive-pair-only lexical orientations, no graph paths."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from .benchmark_lexical_relation_geometry import (WN_ARCHIVE,WN_NOUN,GROUPS,RELATIONS,load_archive,lexical,make_inventory,verify_disjoint,rank_stats)
from .lexical_phase_rotor import (DIMS,BANDWIDTHS,RIDGES,SHRINK,RAW_RIDGES,ROTOR,COMPLEX,EUCLID,RAW,SAME_CONTROLS,ALL_CONTROLS,
    phase_bank,independent_bank,fpe,euclidean,fit_complex,fit_real,score_list)
from .predictive_geometry_uncertainty import group_weights

SEEDS=(330901,330907,330913,330921,330927,330933)

def inventory_table(inv,features):
    ids=np.unique(np.r_[inv.source_ids,inv.candidate_ids.ravel()])
    x=np.stack([features[int(i)]for i in ids]);q=np.searchsorted(ids,inv.source_ids);c=np.searchsorted(ids,inv.candidate_ids)
    if not np.array_equal(ids[q],inv.source_ids)or not np.array_equal(ids[c],inv.candidate_ids):raise AssertionError('fixed entity join')
    if not np.array_equal(x[q],inv.queries)or not np.array_equal(x[c],inv.candidates):raise AssertionError('exact lexical feature join')
    return x,q,c,ids

def pairs(inv,known):
    # The only data passed into supervised fitting: recorded direct positive pair.
    j=np.arange(len(inv.queries));target=inv.candidate_ids[j,inv.positives]
    if not all((int(a),int(b),inv.relation)in known for a,b in zip(inv.source_ids,target)):raise AssertionError('positive not explicit direct pointer')
    return inv.queries,inv.candidates[j,inv.positives],inv.groups

def phase_key(mode,h):
    if mode in COMPLEX:return ('fpe',h)
    if mode in ('chord_identity','chord_shift'):return ('chord',0.)
    if mode=='independent_chord_shift':return ('independent',0.)
    if mode in EUCLID:return ('euclid',0.)
    return ('raw',0.)

def prepare(x,key,omega,ind):
    kind,h=key
    if kind=='fpe':return fpe(x,omega,h)
    if kind=='chord':return euclidean(x,omega,chord=True)
    if kind=='independent':return euclidean(x,ind,chord=True,independent=True)
    if kind=='euclid':return euclidean(x,omega)
    if kind=='raw':return x
    raise ValueError('known feature map')

def config(mode):
    if mode in ('fpe_identity','fpe_random','rotor_direct','rotor_inverse'):return [(h,0.)for h in BANDWIDTHS]
    if mode=='rotor_shrink':return [(h,l)for h in BANDWIDTHS for l in SHRINK]
    if mode in COMPLEX:return [(h,l)for h in BANDWIDTHS for l in RIDGES]
    if mode in ('euclid_identity','chord_identity','raw_lexical'):return [(0.,0.)]
    if mode in ('euclid_diag','raw_ridge','raw_psd'):return [(0.,l)for l in RAW_RIDGES]
    return [(0.,l)for l in RIDGES]

def digest(x):
    v=np.ascontiguousarray(x,dtype='<f8');return hashlib.sha256(v.tobytes()).hexdigest()

def array_bank_bytes(mode,omega,ind):return omega.nbytes if mode in COMPLEX or (mode in EUCLID and mode!='independent_chord_shift')else ind.nbytes if mode=='independent_chord_shift'else 0

def fit_all(fit,cal,known,features,width,seed):
    omega=phase_bank(width,seed);ind=independent_bank(width,seed)
    x,y,g=pairs(fit,known);cx,cq,cc,ids=inventory_table(cal,features)
    embeddings={};positive={};prep_records={}
    def cache(key):
        if key not in embeddings:
            t=time.perf_counter();ex=prepare(cx,key,omega,ind);cal_ms=(time.perf_counter()-t)*1e3
            t=time.perf_counter();px=prepare(x,key,omega,ind);py=prepare(y,key,omega,ind);fit_ms=(time.perf_counter()-t)*1e3
            embeddings[key]=ex;positive[key]=(px,py);prep_records[str(key)]=dict(cal_ms=cal_ms,fit_positive_ms=fit_ms,cal_cache_bytes=ex.nbytes)
        return embeddings[key],positive[key]
    selected={};rows={}
    for mode in COMPLEX+EUCLID+RAW:
        choices=[]
        for h,l in config(mode):
            key=phase_key(mode,h);table,(px,py)=cache(key)
            t=time.perf_counter()
            op=fit_complex(px,py,g,mode,l,seed+7919)if mode in COMPLEX else fit_real(px,py,g,mode,l)
            fit_ms=(time.perf_counter()-t)*1e3
            t=time.perf_counter();score=score_list(op,table,table,cq,cc);score_ms=(time.perf_counter()-t)*1e3
            stat=rank_stats(score,cal)
            # Direct positive reconstruction diagnostic only. Both q and target
            # transformed for the quadratic PSD/diagonal score.
            pred=op.apply(px);truth=op.apply(py)if mode in ('euclid_diag','raw_psd')else py
            loss=float(group_weights(g)@np.mean(abs(pred-truth)**2,axis=1))
            choices.append(dict(h=h,lambda_=l,op=op,cal=stat,fit_ms=fit_ms,cal_score_ms=score_ms,fit_positive_residual=loss))
        choice=max(choices,key=lambda a:(a['cal']['macro_mrr'],-a['lambda_'],-a['h']))
        op=choice['op'];h=choice['h'];key=phase_key(mode,h)
        selected[mode]=(op,key)
        rows[mode]={k:v for k,v in choice.items()if k!='op'}
        rows[mode].update(operator_sha=op.digest,operator_numeric_bytes=op.nbytes,operator_scalar_coefficients=op.nbytes//8,bank_numeric_bytes=array_bank_bytes(mode,omega,ind),
            bandwidth_bytes=8 if mode in COMPLEX else 0,all_cal=[dict(h=c['h'],lambda_=c['lambda_'],macro_mrr=c['cal']['macro_mrr'])for c in choices],
            cal_transform_ms=prep_records[str(key)]['cal_ms'],fit_positive_transform_ms=prep_records[str(key)]['fit_positive_ms'],cal_table_bytes=prep_records[str(key)]['cal_cache_bytes'])
    # All choices made before held inventory table access.
    return omega,ind,selected,rows,prep_records

def held_all(held,features,omega,ind,selected,rows):
    x,q,c,ids=inventory_table(held,features);tables={};prep={};count={}
    for mode,(op,key)in selected.items():
        if key not in tables:
            t=time.perf_counter();tables[key]=prepare(x,key,omega,ind);prep[key]=(time.perf_counter()-t)*1e3
        table=tables[key];ts=[];score=None
        for _ in range(3):
            t=time.perf_counter();score=score_list(op,table,table,q,c);ts.append((time.perf_counter()-t)*1e3)
        rows[mode].update(held=rank_stats(score,held),held_prepared_score_ms=float(np.median(ts)),held_transform_ms=prep[key],held_feature_cache_bytes=table.nbytes,held_entity_count=len(ids),held_bytes_per_entity=table[0].nbytes)
        if mode in COMPLEX:
            # Algebraic real/complex finite-kernel parity on every candidate in
            # first 32 exact held lists. Rotor/chord identity for unit candidates.
            a=op.apply(table[q[:32]]);b=table[c[:32]]
            real_a=np.concatenate((a.real,a.imag),1);real_b=np.concatenate((b.real,b.imag),2)
            r=np.einsum('nd,nkd->nk',real_a,real_b)/a.shape[1]
            err=float(np.max(abs(r-score[:32])))
            if err>1e-12:raise AssertionError('exact complex/real phase score mismatch')
            rows[mode]['real_score_parity']=err
            if mode in ('rotor_direct','rotor_shrink','rotor_inverse','fpe_random','fpe_identity'):
                normerr=float(np.max(abs(abs(a)-1)))
                d0=np.sum(abs(table[q[:16]]-table[q[16:32]])**2,axis=1)
                d1=np.sum(abs(a[:16]-a[16:32])**2,axis=1)
                err=float(np.max(abs(d0-d1)))
                if normerr>1e-12 or err>1e-10:raise AssertionError('unit phase rotation not isometry')
                rows[mode].update(unit_norm_error=normerr,chord_isometry_error=err)
        count[str(key)]=dict(table_bytes=table.nbytes,transform_ms=prep[key])
    return count

def compare(rows,rotor,control):
    a=rows[rotor];b=rows[control];out={}
    for sp in ('cal','held'):
        gain=a[sp]['macro_mrr']-b[sp]['macro_mrr']
        wins=sum(a[sp]['per_group'][g]['mrr']>b[sp]['per_group'][g]['mrr'] for g in b[sp]['per_group'])
        out[sp]=dict(gain=gain,categories_improved=wins,pass_gate=bool(gain>=.01 and wins>=2))
    out['joint']=out['cal']['pass_gate']and out['held']['pass_gate']
    return out

def panel(fit,cal,held,known,features,width,seed):
    t=time.perf_counter();omega,ind,selected,rows,prep=fit_all(fit,cal,known,features,width,seed)
    r=max(ROTOR,key=lambda n:rows[n]['cal']['macro_mrr'])
    same=max(SAME_CONTROLS,key=lambda n:rows[n]['cal']['macro_mrr'])
    allc=max(ALL_CONTROLS,key=lambda n:rows[n]['cal']['macro_mrr'])
    heldprep=held_all(held,features,omega,ind,selected,rows)
    gs=compare(rows,r,same);ga=compare(rows,r,allc)
    return dict(width=width,seed=seed,relation=fit.relation,fit_groups=sorted(set(map(int,fit.groups))),cal_groups=sorted(set(map(int,cal.groups))),held_groups=sorted(set(map(int,held.groups))),
       fit_source_sha=fit.sha,cal_source_sha=cal.sha,held_source_sha=held.sha,fit_count=len(fit.queries),cal_count=len(cal.queries),held_count=len(held.queries),
       fit_entities=len(fit.entity_ids),cal_entities=len(cal.entity_ids),held_entities=len(held.entity_ids),bank_sha=digest(omega),independent_bank_sha=digest(ind),
       cal_rotor=r,cal_same_control=same,cal_all_control=allc,gates_same=gs,gates_all=ga,joint=gs['joint']and ga['joint'],
       rows=rows,fit_cal_preparation=prep,held_preparation=heldprep,wall_seconds=time.perf_counter()-t)

def run(path,out,panel_index=None,resume=False):
    nodes,edges,names=load_archive(path);eligible=[(a,b,r)for a,b,r in edges if nodes[a].group==nodes[b].group and nodes[a].group in GROUPS];known=set(eligible)
    ids=sorted({x for a,b,r in eligible for x in (a,b)});t=time.perf_counter();features={i:lexical(nodes[i])for i in ids}
    print('source',len(nodes),len(edges),len(eligible),len(ids),'features seconds',time.perf_counter()-t,flush=True)
    panels=[]
    if resume:
        old=json.loads(out.read_text());panels=old['panels']
        if old['archive']!=WN_ARCHIVE or old['member']!=WN_NOUN:raise ValueError('source changed')
    keys={(p['seed'],p['relation'],p['width'])for p in panels}
    for i,seed in enumerate(SEEDS):
        if panel_index is not None and i!=panel_index:continue
        order=np.random.default_rng(seed).permutation(GROUPS)
        for rel in RELATIONS:
            fit,cal,held=[make_inventory(nodes,eligible,features,gg,rel,seed,240)for gg in (order[:5],order[5:8],order[8:])]
            verify_disjoint(fit,cal,held)
            for width in DIMS:
                if (seed,rel,width) in keys:continue
                r=panel(fit,cal,held,known,features,width,seed);panels.append(r)
                obj=dict(archive=WN_ARCHIVE,member=WN_NOUN,nodes=len(nodes),direct_pointers=len(edges),eligible_pointers=len(eligible),feature_entities=len(ids),
                   names={str(g):names[g]for g in GROUPS},source='WordNet 3.0 Copyright 2006 Princeton University, NLTK data redistribution; no dataset copied',panels=panels)
                tmp=out.with_name(out.name+'.tmp');tmp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));tmp.replace(out)
                print(seed,rel,width,r['cal_rotor'],r['cal_same_control'],r['cal_all_control'],r['gates_same'],r['gates_all'],r['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--wordnet',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--panel',type=int);a.add_argument('--resume',action='store_true');args=a.parse_args();run(args.wordnet,args.out,args.panel,args.resume)
