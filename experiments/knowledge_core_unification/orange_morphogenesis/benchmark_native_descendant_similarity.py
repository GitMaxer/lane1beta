"""M369 structural IC source semantic fields through same-dose native AMPA.
1024D actual source hierarchy vs degree, IC, identity and shuffled control;
per-neuron sparse source weights fixed, human SimLex audit only. Native
stock basal role port, no output/threshold hook. Actual refractory-admissible
spike event/burst features.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .benchmark_corpus_hdc_geometry import source,WIKI_SHA,WIKI_URL,SIM_SHA
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .lexical_hierarchy_field import LexicalHierarchyField
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from .descendant_specificity import DescendantSpecificityField
from .equal_dose_sparse_sender import EqualDoseSparseSender
from .sparse_basal_source_sender import sparse_basal_context
from .role_phase_carrier import event_burst_features
from ziwago.cortex.column import CorticalColumn
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,data,sl):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;ix={w:i for i,w in enumerate(vocab)};a,key,keys,fixed_input=prepare(core,seed,data,transactional_index=True,advanced_paths=True);f=LexicalHierarchyField(a,incremental_degree=True);l=a.lexical.pin();p=a.paths.pin();desc=DescendantSpecificityField(f.hierarchy,expected_pin=p);rng=np.random.default_rng(seed+369000);allpairs=[r for r in sl if r['word1'] in ix and r['word2'] in ix];cache={};pairs=[];attempts=0
    def get(word):
        if word in cache:return cache[word]
        cue=key(word);h=f.read(cue,(),expected_lexical=l,expected_paths=p,width=1024,mode='specific')
        if h is None or np.linalg.norm(h.field)<=1e-12 or np.linalg.norm(h.self_field)<=1e-12:cache[word]=None;return None
        assert f.verify(h,cue,(),expected_lexical=l,expected_paths=p);assert h.lexical.lexical_receipt.row==ix[word];parts=[]
        for x in h.hierarchy:
            z=desc.read(x,expected_pin=p,depth=8,weighting='ic');assert desc.verify(z,expected_pin=p);parts.append(z.field)
        ic=np.mean(np.stack(parts),axis=0);ic=ic/max(1e-12,float(np.linalg.norm(ic)));cache[word]=(cue,h,ic);return cache[word]
    for i in rng.permutation(len(allpairs)):
        r=allpairs[i];u,v=r['word1'],r['word2'];attempts+=1
        if get(u) is not None and get(v) is not None:pairs.append((u,v,float(r['SimLex999']),bool(membership.get(ix[u],set())&membership.get(ix[v],set()))))
        if len(pairs)>=12:break
    if len(pairs)<8:return dict(seed=seed,qualified=False,reason='fewer than eight qualified paired words',attempts=attempts)
    words=sorted({w for u,v,_,_ in pairs for w in (u,v)});perm=np.roll(np.array(words),1);core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False;columns=core.moe_cortex.columns
    senders={id(c):EqualDoseSparseSender(c.dendrite.n,1024,seed+369131+k) for k,c in enumerate(columns)}
    owners=[c.dendrite for c in columns];warm=0.
    for word in ('standing','turn slowly','observe','move forward','stay still','walking','remember','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(word))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn) for c in columns];ticks=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    root=digest();snap=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest();core.moe_cortex.capture_zone_afferents=True
    def install(field):
        img=[physical_image(c.dendrite) for c in columns];clock=int(core.chemistry.tick)
        for c in columns:senders[id(c)].set(field,2.)
        assert all(equal_image(a1,physical_image(c.dendrite)) for a1,c in zip(img,columns));assert fixed==[pin(c.dendrite.w_syn) for c in columns] and int(core.chemistry.tick)==clock
    def collect(cue,n):
        nonlocal ticks
        sp=[];me=[];vol=[];tree=[];soma=[];direct=[];dose=0.;x=torch.as_tensor(cue,dtype=columns[0].dendrite.w_syn.dtype,device=columns[0].dendrite.w_syn.device)
        for _ in range(n):
            v=core._single_tick_cortical_step(x,hippocampal_learning_override=False);sp.append(v.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(v.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));gs=[]
            for c in columns:
                d=c.dendrite;linear=(d._last_branch_act*d.alpha.unsqueeze(0)).sum(-1);g=8.*torch.tanh(.18*linear+.025*linear.square()) if d.enable_deep_7level else linear.clamp(0.,8.);gs.append(g.detach().float().cpu().numpy().ravel().copy())
            tree.append(np.concatenate(gs));soma.append(np.concatenate([c.pyr.v_s.detach().float().cpu().numpy().ravel().copy() for c in columns]));ff=v.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            direct.append(np.concatenate([senders[id(c)].last.detach().cpu().numpy().ravel() for c in columns]));dose+=float(np.sum(direct[-1]**2))
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol,tree,soma,direct)),dose
    def same(a1,b):return all(np.array_equal(x,y) for x,y in zip(a1,b))
    traces={};fields={};dose={m:[] for m in ('hierarchy','ic','self','shuffled','zero')};exact=0
    try:
        legal_gap=max(int(np.ceil(c.pyr.cfg.refractory))+1 for c in columns);gap=2*legal_gap;prefix_ticks=max(12,gap);dwell=24;assert dwell>2*gap
        with sparse_basal_context(CorticalColumn,senders):
            for j,w in enumerate(words):
                cue,h,ic=cache[w];assert f.verify(h,cue,(),expected_lexical=l,expected_paths=p);fields[w]={'hierarchy':h.field,'ic':ic,'self':h.self_field,'shuffled':cache[str(perm[j])][2],'zero':np.zeros(1024)};traces[w]={};prefix=None
                for mode,v in fields[w].items():
                    restore();install(np.zeros(1024));pr,_=collect(cue,prefix_ticks)
                    if prefix is None:prefix=pr
                    else:assert same(prefix,pr)
                    install(v);x,d=collect(cue,dwell);traces[w][mode]=x+event_burst_features(pr[0],x[0],gap=gap);dose[mode].append(d)
                if j<4:
                    restore();install(np.zeros(1024));pr,_=collect(cue,prefix_ticks);assert same(prefix,pr);install(ic);x,_=collect(cue,dwell);x=x+event_burst_features(pr[0],x[0],gap=gap);assert same(x,traces[w]['ic']);exact+=1
                if j%8==0:print(seed,'words',j+1,'of',len(words),flush=True)
        def cos(x,y):
            a1=np.asarray(x,dtype=np.float64).ravel();b=np.asarray(y,dtype=np.float64).ravel();n=np.linalg.norm(a1)*np.linalg.norm(b);return float(a1@b/n) if n>1e-12 else None
        def corr(v,w):return float(spearmanr(v,w).statistic) if len(v)>3 and np.ptp(v)>0 and np.ptp(w)>0 else None
        report={}
        for mode in ('hierarchy','ic','self','shuffled'):
            numeric=[cos(fields[u][mode],fields[v][mode]) for u,v,score,shared in pairs];human=[score for u,v,score,shared in pairs];out=dict(numeric_rho=corr(numeric,human),mean_dose=float(np.mean(dose[mode])))
            for k,name in enumerate(('spikes','mesh','branch','tree_g','soma_v','source_g','event_onsets','burst_onsets','event_count','burst_count','burst_fraction')):
                rows=[]
                for j,(u,v,score,shared) in enumerate(pairs):
                    x=traces[u][mode][k]-traces[u]['zero'][k];y=traces[v][mode][k]-traces[v]['zero'][k];q=cos(x,y)
                    if q is not None:rows.append((q,score,numeric[j],shared))
                other=[r for r in rows if not r[3]];out[name]=dict(covered=len(rows),human_rho=corr([r[0] for r in rows],[r[1] for r in rows]),field_rho=corr([r[0] for r in rows],[r[2] for r in rows]),other_covered=len(other),other_human_rho=corr([r[0] for r in other],[r[1] for r in other]))
            report[mode]=out
        assert input_weights(core)==fixed_input;return dict(seed=seed,qualified=True,pairs=len(pairs),attempts=attempts,unique_words=len(words),partial_pairs=sum(cache[u][1].partial or cache[v][1].partial for u,v,_,_ in pairs),ambiguous_pairs=sum(len(cache[u][1].hierarchy)>1 or len(cache[v][1].hierarchy)>1 for u,v,_,_ in pairs),exact_replay=exact,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,metrics=report)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);_,_,_,_,_,sl=source(a.assets);panels=[]
    for seed in (369101,369111,369121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,sl);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='1024D actual source structural IC vs degree, identity/shuffled fields same norm sparse native basal AMPA; human audit only, refractory-legal events, no output hook',sources=[OEWN_URL,WIKI_URL,'https://fh295.github.io/simlex','https://arxiv.org/abs/cmp-lg/9511007'],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,simlex_sha=SIM_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
