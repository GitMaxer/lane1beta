"""Structural-only joint coverage and FIT-only ensemble comparison at actual
native width64; same stock signs/phases/hash bytes, detached archived h.
No new physical or training ticks, no semantic output/target feedback.
"""
from __future__ import annotations
import argparse,json,lzma,statistics,collections
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from time import perf_counter_ns
import numpy as np
from .joint_hash_coverage import Layout,SPEC,NAMES,structural,random_layout,uniform_independent,constrained_shared
from .collision_hash_design import roles,apply_hash
from .benchmark_collision_hash_design import load_c,sha,need
from .benchmark_collision_hash_injective import unique_gallery
from .native_operator_bank import OperatorKernel
from .native_hash_qualification import fixed_kernel
from .engine import OperatorBank,KnowledgeFrame
from ..blue_zone_activation.geometry import Geometry
FIT=(12149,13411)
HELD=(12157,13417,13843,13853)
FIELDS=('object','relation','context')
EDGES=((0,1),(0,2),(1,2))
PAGES=(3,4,5,7)

def read(p):return json.loads(lzma.decompress(p.read_bytes()))
def source_pools(folder):
    pools,src=load_c(folder);p=folder/'collision_hash_injective_evidence_native_c.json.xz';c=read(p);src[p.name]=sha256(p.read_bytes()).hexdigest()
    for owner in (13843,13853):
        r=c['new_owners'][f'owner{owner}'];h=np.asarray(r['pool'],dtype=np.float64);need(len(h)==len(r['source_info']['source_records']),'observed C source inventory')
        for x,s in zip(h,r['source_info']['source_records']):need(sha(x)==s['h_sha'],'exact archived h bytes')
        need(r['source_info']['clock_unchanged'],'source qualification no ticks');pools[owner]=h
    return pools,src

def norm_rows(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def outer(a,b):return (a[:,:,None]*b[:,None,:]).reshape(len(a),-1)
def binds(sk,a,b):return apply_hash(sk,outer(a,b))
def triple(a,b,c):return (a[:,:,None,None]*b[:,None,:,None]*c[:,None,None,:]).reshape(len(a),-1)

def raw_unit_gram(z):
    u=norm_rows(z);return z@z.T,u@u.T
def delta(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30))

class OwnerPanel:
    def __init__(self,owner,frames,len_novel=48):
        self.owner=owner;self.kernel=OperatorKernel(Geometry(owner+12150),owner+278)
        g,meta=unique_gallery(frames,owner+1903,n=len_novel)
        self.data={'observed':frames,'novel_composites':g};self.novel_meta=meta;self.f={};self.ref={};self.ref_unit={}
        for tag,h in self.data.items():
            f=tuple(self.kernel.bank.phases[n].apply_real(a)for n,a in zip(FIELDS,roles(h),strict=True));self.f[tag]=f
            z={n:outer(f[i],f[j])for n,(i,j)in zip(NAMES[:3],EDGES)}
            z['abc']=triple(*f);self.ref[tag]={n:raw_unit_gram(v)for n,v in z.items()}
    def features(self,layout,tag):
        bank=layout.apply_stock_signs(self.kernel.bank.sketches);f=self.f[tag];bridge=self.kernel.bank.phases['bridge']
        # Actual hybrid programs for p01/p02/p12; page7 intermediate p01
        # and bridge phase then abc. Explicit product scatter instead of
        # native dense accumulation; mathematical parity verified separately.
        x={n:bridge.apply_real(binds(bank[n],f[i],f[j]))for n,(i,j)in zip(NAMES[:3],EDGES)}
        x['abc']=binds(bank['abc'],x['p01'],f[2])
        return bank,x
    def metrics(self,layout,tag,detail=False):
        bank,x=self.features(layout,tag);refs=self.ref[tag];per={}
        xx=[];rr=[]
        for n in NAMES:
            g,u=raw_unit_gram(x[n]);r,v=refs[n];per[n]=dict(raw_gram_rel=delta(g,r),unit_gram_rel=delta(u,v),zero_outputs=int(np.sum(np.linalg.norm(x[n],axis=1)<1e-12)),distinct_output_bytes=len({a.tobytes()for a in x[n]}))
            xx.append(u);rr.append(v)
        joint=delta(sum(xx),sum(rr))
        out=dict(pages=per,joint_unit_gram_rel=joint,mean_unit_gram_rel=float(np.mean([p['unit_gram_rel']for p in per.values()])),fit_objective=float(np.mean([joint]+[p['unit_gram_rel']for p in per.values()])))
        if detail:
            # Final abc stage conditional on already-compressed p01, so the
            # direct triple reference above never hides first-stage loss.
            g,u=raw_unit_gram(outer(x['p01'],self.f[tag][2]));a,b=raw_unit_gram(x['abc'])
            out['abc_stage_only']=dict(raw_gram_rel=delta(a,g),unit_gram_rel=delta(b,u))
            out['conditioning']=self.condition(bank,x,tag);out['actual_dense_program_check']=self.check(bank,x,tag)
        return out
    def check(self,sk,x,tag):
        b=OperatorBank(self.kernel.bank.phases,sk);h=self.data[tag];maxerr=0.;bit=0;n=0;costs=collections.Counter()
        for i,row in enumerate(h[:4]):
            frame=KnowledgeFrame(row)
            for name,page in zip(NAMES,PAGES):
                p=self.kernel.programs['hybrid',page];need(b.compile(frame,p)==self.kernel.bank.compile(frame,p)==(64,True),'same exact native program topology')
                y=b.execute(frame,p);a=x[name][i];err=float(np.max(abs(a-y.output)));maxerr=max(maxerr,err);bit+=a.tobytes()==y.output.tobytes();n+=1
                need(err<=2e-12*max(1.,float(np.max(abs(y.output)))),'actual dense program mathematical parity')
                costs.update(asdict(y.cost))
        return dict(checks=n,bitwise=bit,max_abs=maxerr,actual_dense_costs=dict(costs))
    def condition(self,sk,x,tag):
        f=self.f[tag];bridge=self.kernel.bank.phases['bridge'];rows=collections.defaultdict(list);skipped=collections.Counter()
        def add(stage,A,scale):
            if scale<=1e-20:skipped[stage]+=1;return
            v=A/scale;sv=np.linalg.svd(v,compute_uv=False);rank=int(np.sum(sv>1e-10));dim=len(A);g=v@v.T
            rows[stage].append(dict(dim=dim,rank=rank,deficient=rank<dim,gram_rel=delta(g,np.eye(dim)),min_sv=float(sv[-1]),condition=float(sv[0]/sv[-1])if sv[-1]>1e-10 else None))
        def pair(n,a,c):
            p,q=len(a),len(c);A=binds(sk[n],np.repeat(a[None,:],q,axis=0),np.eye(q));B=binds(sk[n],np.eye(p),np.repeat(c[None,:],p,axis=0))
            add(n,A,float(np.linalg.norm(a)));add(n,B,float(np.linalg.norm(c)))
        for t in range(min(8,len(self.data[tag]))):
            a,c,d=(q[t]for q in f);xy=x['p01'][t]
            pair('p01',a,c);pair('p02',a,d);pair('p12',c,d);pair('abc',xy,d)
            A=bridge.apply_real(binds(sk['p01'],np.eye(24),np.repeat(c[None,:],24,axis=0)));A=binds(sk['abc'],A,np.repeat(d[None,:],24,axis=0));add('chain_object',A,float(np.linalg.norm(c)*np.linalg.norm(d)))
            B=bridge.apply_real(binds(sk['p01'],np.repeat(a[None,:],24,axis=0),np.eye(24)));B=binds(sk['abc'],B,np.repeat(d[None,:],24,axis=0));add('chain_relation',B,float(np.linalg.norm(a)*np.linalg.norm(d)))
            C=binds(sk['abc'],np.repeat(xy[None,:],16,axis=0),np.eye(16));add('chain_context',C,float(np.linalg.norm(a)*np.linalg.norm(c)))
        out={}
        for stage,r in rows.items():
            cond=[a['condition']for a in r if a['condition']is not None]
            out[stage]=dict(panels=len(r),deficient=sum(a['deficient']for a in r),skipped_zero=skipped[stage],conditional_gram_mean=float(np.mean([a['gram_rel']for a in r])),min_sv_p05=float(np.quantile([a['min_sv']for a in r],.05)),finite_condition_p95=float(np.quantile(cond,.95))if cond else None,rows=r)
        return out

def desc(layout):
    return dict(name=layout.name,shared_roles=layout.shared,pin=layout.pin,maps={n:dict(left=a.tolist(),right=b.tolist())for n,(a,b)in zip(NAMES,layout.maps)},structural=structural(layout))

def selection(fit):
    families={'random_independent':[],'random_shared':[],'uniform_independent':[],'joint_constrained':[]}
    for i in range(32):
        families['random_independent'].append((random_layout(14301+i),dict(seed=14301+i)))
        families['random_shared'].append((random_layout(14371+i,shared=True),dict(seed=14371+i)))
    for i in range(8):
        families['uniform_independent'].append((uniform_independent(14431+i),dict(seed=14431+i)))
    for i in range(12):
        t=perf_counter_ns();z,m=constrained_shared(14471+i,steps=1024,structured_start=i%2==0);m['search_ns']=perf_counter_ns()-t
        families['joint_constrained'].append((z,m))
    all_rows={};winners={}
    for name,pool in families.items():
        rows=[]
        for i,(z,m)in enumerate(pool):
            st=structural(z)
            measurements={str(o.owner):{tag:o.metrics(z,tag)['fit_objective']for tag in o.data}for o in fit}
            val=float(np.mean([v for p in measurements.values()for v in p.values()]))
            rows.append(dict(index=i,layout=desc(z),search=m,fit_unit_gram_objective=val,fit_panels=measurements))
        structural_index=min(range(len(rows)),key=lambda i:(-rows[i]['layout']['structural']['min_coverage'],rows[i]['layout']['structural']['sum_deficits'],rows[i]['layout']['structural']['max_cv2'],rows[i]['layout']['structural']['sum_cv2']))
        eligible=[i for i,r in enumerate(rows)if r['layout']['structural']['min_coverage']==64];need(bool(eligible),'no full-coverage candidate family')
        fit_index=min(eligible,key=lambda i:rows[i]['fit_unit_gram_objective']);winners[name+'_structural']=pool[structural_index][0];winners[name+'_fit']=pool[fit_index][0]
        all_rows[name]=dict(structural_pick=structural_index,fit_pick=fit_index,full_coverage_count=len(eligible),count=len(rows),rows=rows)
        print(name,'coverage',len(eligible),len(rows),'structural',structural_index,'FIT',fit_index,flush=True)
    return winners,all_rows

def native_layouts(owner):
    geo=Geometry(owner+12150)
    return {arm:Layout.from_sketches(arm,fixed_kernel(geo,owner,arm).bank.sketches)for arm in ('stock_hash','random_injective','balanced_stride_injective')}

def archived_native_proof(folder):
    out=[]
    for owner in (14231,14233):
        p=folder/f'native_hash_qualification_evidence_{owner}.json.xz';r=read(p);z=native_layouts(owner);rows={}
        for arm,layout in z.items():
            old=r['arms'][arm]['hash_proof'];e=structural(layout)
            for n,(a,b)in zip(NAMES,layout.maps):
                need(a.tolist()==old[n]['left']['hash']and b.tolist()==old[n]['right']['hash'],'actual native archived qualification hash map exact')
                need(e['edges'][n]['coverage']==old[n]['pair_sum_buckets'],'actual qualification coverage exact')
            rows[arm]=e
        out.append(dict(owner=owner,archive_sha=sha256(p.read_bytes()).hexdigest(),arms=rows))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,default=Path(__file__).parent);a=p.parse_args()
    pools,archives=source_pools(a.folder);fit=[OwnerPanel(o,pools[o])for o in FIT];held=[OwnerPanel(o,pools[o])for o in HELD]
    selected,trials=selection(fit);proof=archived_native_proof(a.folder);out=[]
    for o in held:
        maps={**native_layouts(o.owner),**selected};r=dict(owner=o.owner,stock_sign_sha={n:sha(np.r_[t.left_sign,t.right_sign])for n,t in o.kernel.bank.sketches.items()},frames=pools[o.owner].tolist(),novel_meta=o.novel_meta,candidates={})
        for name,z in maps.items():
            sk=z.apply_stock_signs(o.kernel.bank.sketches);need(sum(v.nbytes for v in sk.values())==1872,'common exact hash bytes')
            r['candidates'][name]=dict(layout=desc(z),hash_bytes=1872,panels={tag:o.metrics(z,tag,detail=True)for tag in o.data})
        out.append(r);print('held',o.owner,len(o.data['observed']),len(o.data['novel_composites']),flush=True)
    raw=dict(scope='detached actual archived h; native hybrid width64 topology; no native ticks/semantic outcomes',new_physical_ticks=0,fit_owners=FIT,held_owners=HELD,archive_sha=archives,
        fit_sources={str(o.owner):dict(observed=pools[o.owner].tolist(),novel_meta=o.novel_meta)for o in fit},
        structural_native_proof=proof,fit_selection=trials,held=out)
    (a.folder/'joint_hash_coverage_evidence.json.xz').write_bytes(lzma.compress(json.dumps(raw,separators=(',',':'),allow_nan=False).encode(),preset=6))
    summary=dict(new_physical_ticks=0,fit_owners=FIT,held_owners=HELD,structural_native_proof=proof,fit_selection={n:{k:v for k,v in x.items()if k!='rows'}for n,x in trials.items()},held=[dict(owner=o['owner'],candidates={n:dict(structural=v['layout']['structural'],hash_bytes=v['hash_bytes'],panels={tag:{**{k:x for k,x in p.items()if k!='conditioning'},'conditioning':{r:{k:v for k,v in s.items()if k!='rows'}for r,s in p['conditioning'].items()}}for tag,p in v['panels'].items()})for n,v in o['candidates'].items()})for o in out])
    (a.folder/'joint_hash_coverage_evidence_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print('complete',flush=True)
if __name__=='__main__':main()
