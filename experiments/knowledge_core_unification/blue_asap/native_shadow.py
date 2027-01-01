"""Purely observational actual native readout channel-allocation diagnostic."""
import json, random, sys
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as u
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import digest, select_hypothesis, transport
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

@contextmanager
def shadow(owner, provider, key, rows):
    ro=owner.dendritic_plateau_readout; R=type(ro); orig=R.predict_next_token_logits
    def wrapped(self,v2,v1,vc,pos,q,candidate_cols=None,*,h_prev=None,s_emitted=None,channel_mask=None):
        base=orig(self,v2,v1,vc,pos,q,candidate_cols,h_prev=h_prev,s_emitted=s_emitted,channel_mask=channel_mask)
        if self is not ro or pos!=0 or rows: return base
        if base.numel()<=1: return base
        saved=self.last_sparse_rows.clone()
        try:
            with torch.no_grad():
                panel=provider(u.prompt(key),q.detach().clone(),owner)
                if panel is None: return base
                winner,status=select_hypothesis(panel)
                record={'status':status,'q':digest(q),'base':digest(base),'base_len':int(base.numel()),'branch_passes':0,'physical_intervention':False}
                if winner is None: rows.append(record); return base
                qn=F.normalize(q,dim=0)
                def components(cue):
                    d=self.compute_dendritic_plateau_state(v2,v1,vc,pos,cue,h_prev=h_prev,s_emitted=s_emitted)
                    return self._readout_components(d,qn,len(self.col_to_tok),candidate_cols,channel_mask=channel_mask)
                stock=components(qn); record['branch_passes']+=1
                h=[]; amps=[]
                for packet,tiles in transport(panel):
                    for tile in tiles:
                        amp=float(np.linalg.norm(tile.astype(np.float64)))
                        if amp<=1e-12: continue
                        part=components(F.normalize(torch.as_tensor(np.array(tile,copy=True),device=q.device,dtype=q.dtype),dim=0)); record['branch_passes']+=1
                        if packet.record_id==winner: h.append(part); amps.append(amp)
                if not h: rows.append(record); return base
                names=tuple(stock); record['channel_keys']=names
                if any(set(p)!=set(names) for p in h): raise RuntimeError('channel keys changed')
                def group(name):
                    if name in ('dendritic','core'): return 0
                    if name in ('swr','bank'): return 1
                    return None
                if None in [group(n) for n in names] or len(set(group(n) for n in names))!=2:
                    record['status']='unqualified_channel_groups'; rows.append(record); return base
                total=sum(amps); hb={n:sum(p[n]*(w/total) for p,w in zip(h,amps)) for n in names}
                rowcols=self.col_to_tok if candidate_cols is None else [self.col_to_tok[c] for c in candidate_cols]
                variants={}
                for mode,g in [('A_channel_specialized',1.),('B_channel_uniform',.5),('C_channel_hybrid_fixed',.75),('sham_swap',0.)]:
                    v=sum(hb[n]*(g if group(n)==0 else 1-g)+stock[n]*(1-g if group(n)==0 else g) for n in names)
                    if not torch.isfinite(v).all() or v.shape!=base.shape: raise RuntimeError('invalid native score')
                    variants[mode]={'sha':digest(v),'argmax_token':int(rowcols[int(v.argmax())]),'centered_norm':float((v-v.mean()).norm())}
                record.update(variants=variants,stock_recomputed_close=bool(torch.allclose(sum(stock.values()),base,atol=1e-6,rtol=1e-5)),candidate_vocabulary=[int(i) for i in rowcols]); rows.append(record)
        finally: self.last_sparse_rows=saved
        return base
    R.predict_next_token_logits=wrapped
    try: yield
    finally: R.predict_next_token_logits=orig

def run(root,seed=13037):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in u.VOCAB})); (root/'merges.txt').write_text('#version: 0.2\n')
    torch.set_num_threads(1); torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    owner=fixture.owner(seed,root); owner.ba44_syntax_enabled=True; owner.ba44_syntax_gain=float(owner.ba44_syntax_bridge.SNN_SYNTAX_GAIN); owner.life.cfg.ticks_per_token=4; owner.life.cfg.language_full_window=True
    mapping=tuple(map(int,np.random.default_rng(seed+581).permutation([6,7])))
    train=[]
    for i,k in enumerate(u.A_TRAIN*3): train.append(u._train_lesson(owner,None,'stock',k,mapping,i+1,'A'))
    provider=u.SourceProvider(owner,seed,'hybrid'); cases=[]
    for key in u.A_TRAIN+u.A_HELD:
        pre=capture_native_checkpoint(owner); control=u._run_free(owner,None,'stock',key,mapping)
        rows=[]; provider.begin(training=False); bank=provider.bank.digest
        with shadow(owner,provider,key,rows): observed=u._run_free(owner,None,'stock',key,mapping)
        assert capture_native_checkpoint(owner)==pre and bank==provider.bank.digest
        parity=all(control[x]==observed[x] for x in ('tokens','finish_reason','ca3_query','ticks')) and [r['frames'] for r in control['physical']]==[r['frames'] for r in observed['physical']]
        if not parity: raise RuntimeError('shadow changed physical result')
        cases.append({'key':key,'expected':control['expected'],'control_tokens':control['tokens'],'eos':control['natural_eos'],'control_ticks':control['ticks'],'shadow_ticks':observed['ticks'],'shadow':rows,'exact_physical_frame_parity':parity})
    return {'baseline':'b919dcfc3007c3cd91cf86ca89150c800b57f8ef','seed':seed,'status':'diagnostic_shadow_not_native_architecture','registered_vocab':len(u.VOCAB),'train_ticks':sum(x['ticks'] for x in train),'physical_ticks':sum(x['ticks'] for x in train)+sum(x['control_ticks']+x['shadow_ticks'] for x in cases),'cases':cases}
if __name__=='__main__': print(json.dumps(run(sys.argv[1],int(sys.argv[2])),indent=2))
