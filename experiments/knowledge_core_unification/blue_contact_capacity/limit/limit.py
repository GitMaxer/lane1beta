"""Exact current AGN chart and actual DendriticTree; diagnostic rank and witnesses.
No Flat, language, HKB change or external teacher. Chart diversity is an offline
upper bound, not a proof a recurrent decoder retains all measurements.
"""
from pathlib import Path
import argparse,copy,json,numpy as np,torch
try:
    from experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.contact_transport import ContactProjector
except ModuleNotFoundError:  # standalone exact-source development checkout
    from blue_contact_upstream.contact_transport import ContactProjector
from ziwago.core.dendrite import DendriticTree

B,D=7,64
WAVES=(1,2,4,7,8,16,32,64)

def make(seed):
    tree=DendriticTree(32,64,n_branch=7,seed=seed)
    mask=(torch.arange(B)[:,None]==tree.mask[None,:]).numpy()
    return tree,mask

def rank(a):
    z=np.linalg.svd(a,compute_uv=False);return int((z>max(a.shape)*np.finfo(np.float64).eps*z.max()).sum()) if len(z) and z.max()>0 else 0

def rank_panel(tree,mask,seed):
    w=tree.w_syn.detach().numpy().astype(np.float64);charts=[ContactProjector(mask,seed=seed*100+t) for t in range(max(WAVES))];out=[]
    for t in WAVES:
        row=dict(waves=t,contact_upper=int(sum(min(D,t*len(charts[0].indices[b])) for b in range(B))),somatic_route_upper=7*min(64,t))
        for mode in ('balanced','dense','repeat'):
            proj=charts[:t] if mode!='repeat' else [charts[0]]*t;mode0=mode if mode!='repeat' else 'balanced';cr=[];sr=[];cond=[]
            for b,ids in enumerate(charts[0].indices):
                maps=[p.chart(b,mode0) for p in proj];m=np.concatenate(maps,axis=0);q=np.stack([w[b,ids]@a for a in maps]);cr.append(rank(m));sr.append(rank(q));s=np.linalg.svd(q,compute_uv=False);cond.append(float(s[0]/s[-1]) if len(s)==64 and s[-1]>1e-12 else None)
            row[mode]=dict(contact_rank=sum(cr),branch_ranks=cr,weighted_branch_rank=sum(sr),weighted_ranks=sr,weighted_full_condition=cond)
        out.append(row)
    return out,charts

def collision_pair(p,b):
    # Same signed bin, same norm, different content coordinate; actual FP32
    # projection includes source energy/active metadata and stable budget.
    bins=p._physical_bins[b];weights=p._weights[b]
    for i in range(D):
        for j in range(i+1,D):
            if bins[i]==bins[j]:
                x=np.zeros(D,np.float32);y=x.copy();x[i]=np.sign(weights[i]);y[j]=np.sign(weights[j]);return x,y,i,j
    raise RuntimeError('no hash collision')

def same(a,b):return a.detach().cpu().contiguous().numpy().tobytes()==b.detach().cpu().contiguous().numpy().tobytes()

def physical_witness(tree,charts):
    p=charts[0];w=tree.w_syn.detach();rows=[];z=torch.zeros(1,tree.n);ap=z-70
    for b in range(B):
        u,v,i,j=collision_pair(p,b);x=np.zeros((B,D),np.float32);y=x.copy();x[b]=u;y[b]=v
        f,g=p.project(x),p.project(y);a=torch.from_numpy(f.values.copy())[None];c=torch.from_numpy(g.values.copy())[None]
        if not same(a,c) or f.source_squared_norm!=g.source_squared_norm or f.delivered_squared_norm!=g.delivered_squared_norm:raise RuntimeError('contact witness failed')
        ta,tb=copy.deepcopy(tree),copy.deepcopy(tree);ga=ta.step(a,z,apical_potential=ap);gb=tb.step(c,z,apical_potential=ap)
        # Second, distinct-contact equal-L2 kernel of the actual weighted
        # branch sum; verify exact FP32 raw branch projection before claiming.
        ids=p.indices[b];found=None
        for i0 in range(len(ids)):
            for j0 in range(i0+1,len(ids)):
                k,l=map(int,(ids[i0],ids[j0]));t=torch.zeros(1,D);t[0,k]=w[b,l];t[0,l]=-w[b,k];s=-t
                q=t@w.T;r=s@w.T
                if same(q,r) or torch.equal(q,r):
                    # No all-zero contact or unequal dose; compare actual
                    # branch state, activation, plateaus, returned drive.
                    if torch.count_nonzero(t)!=2 or not torch.equal(t.norm(),s.norm()):continue
                    t1,t2=copy.deepcopy(tree),copy.deepcopy(tree);o1=t1.step(t,z,apical_potential=ap);o2=t2.step(s,z,apical_potential=ap)
                    found=dict(contacts_distinct=not same(t,s),l2=float(t.norm()),raw_equal_numeric=torch.equal(q,r),raw_equal_bytes=same(q,r),raw_max=float(q.abs().max()),tree_out_equal=same(o1,o2),branch_v_equal=same(t1.branch_v,t2.branch_v),branch_act_equal=same(t1._last_branch_act,t2._last_branch_act),plateau_equal=same(t1._last_on,t2._last_on));break
            if found:break
        rows.append(dict(branch=b,logical_coordinates=[i,j],contact_same_bytes=same(a,c),tree_out_equal=same(ga,gb),branch_v_equal=same(ta.branch_v,tb.branch_v),same_source_l2=f.source_squared_norm==g.source_squared_norm,matched_dose=f.delivered_squared_norm==g.delivered_squared_norm,secondary_contact_null=found))
    return rows

def normalize(f,p):
    # Detached dose-matched control: retain actual signed support; normalize
    # each nonzero lane to unit L2. This is not a native AGN default.
    a=f.values.copy()
    for ids in p.indices:
        n=np.linalg.norm(a[ids]);assert n>0;a[ids]/=n
    return a

def content_panel(tree,charts,seed):
    # balanced labels on exact deliberately chosen first-chart collision;
    # other unrelated lane context varies by disjoint source panels.
    rng=np.random.default_rng(seed+50);p=charts[0];w=tree.w_syn.detach().numpy();results=[]
    for b in range(B):
        a,c,_,_=collision_pair(p,b);x=[];labels=[];source=[]
        for group in range(24):
            h=np.zeros((B,D),np.float32)
            for k in range(B):
                i=rng.integers(D);h[k,i]=rng.choice([-1.,1.])
            for label,v in enumerate((a,c)):
                g=h.copy();g[b]=v;x.append(g);labels.append(label);source.append(group)
        labels=np.array(labels);source=np.array(source);fit=source<8;cal=(source>=8)&(source<12);held=source>=12;assert not set(source[fit])&set(source[held]);x=np.array(x)
        for t in (1,2,4,8):
            for mode in ('repeat','balanced','dense'):
                ps=[p]*t if mode=='repeat' else charts[:t];mode0='balanced' if mode=='repeat' else mode
                # For dense, every branch uses all its contacts; balanced/repeat
                # exactly 7 nonzero contacts per tick. Dense has larger contact
                # count, used as an upper control only, not matched sparse cost.
                vals=[];count=0;energy_min=1e9;energy_max=0.
                for g in x:
                    frames=[]
                    for q in ps:
                        f=q.project(g,mode=mode0,budget=64);v=normalize(f,q);frames.append(v);count+=int(np.count_nonzero(v));en=float(np.dot(v,v));energy_min=min(energy_min,en);energy_max=max(energy_max,en)
                    vals.append(frames)
                vals=np.array(vals);ids=p.indices[b];contact=vals[:,:,ids].reshape(len(x),-1);branch=(vals@w.T)[:,:,b]
                views={'contacts':contact,'native_weighted_sums':branch};scores={}
                for name,X in views.items():
                    # Fit only class centroids of the roles on source-disjoint
                    # contexts; no classifier or class ID in projector.
                    m=np.stack([X[fit&(labels==i)].mean(0) for i in (0,1)]);dist=np.square(X[:,None,:]-m[None,:,:]).sum(-1);pred=dist.argmin(1)
                    diff=np.linalg.norm(X[held][::2]-X[held][1::2],axis=1);scores[name]=dict(correct=int((pred[held]==labels[held]).sum()),total=int(held.sum()),cal=int((pred[cal]==labels[cal]).sum()),cal_total=int(cal.sum()),both_role_pairs=int(np.all((pred[held]==labels[held]).reshape(-1,2),axis=1).sum()),distinct_pairs=int((diff>1e-7).sum()),pair_total=len(diff),mean_l2=float(diff.mean()))
                results.append(dict(branch=b,waves=t,mode=mode,contacts_per_frame=count/(len(x)*t),energy_min=energy_min,energy_max=energy_max,scores=scores))
    return results

def run(seeds):
    out=[]
    for seed in seeds:
        tree,mask=make(seed);r,p=rank_panel(tree,mask,seed);out.append(dict(seed=seed,mask_counts=mask.sum(1).tolist(),contact_rank=r,exact_witnesses=physical_witness(tree,p),content_panel=content_panel(tree,p,seed)))
    return dict(scope='detached exact current chart plus actual DendriticTree two witness calls per branch; rank diagnostic and synthetic class retrieval, not Flat/MESH or semantic learning',seeds=seeds,records=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[15901,15907,15913,15919,15923,15929,15931,15937]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(run(a.seeds),indent=2,allow_nan=False))
