"""Full registered GPT2 native paired read pilot, one real additional CA3-context wave.
Not HKB lookup, not adaptive policy, not autonomous knowledge acquisition.
Fixed first and second physical windows, same trained owner and no target inference.
"""
from contextlib import contextmanager
from pathlib import Path
from hashlib import sha256
import argparse,json,random
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import BranchPacket,PacketSet
try: from .native_refine_probe import scoped_refinement
except ImportError: from native_refine_probe import scoped_refinement

ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}

@contextmanager
def actual_ca3(owner):
    C=type(owner);orig=C._language_token_components; state={}
    def components(self,q,prefix,pos,*args,**kwargs):
        if self is not owner:return orig(self,q,prefix,pos,*args,**kwargs)
        state['q']=q.detach().clone()
        try:return orig(self,q,prefix,pos,*args,**kwargs)
        finally:state.clear()
    def provider(_text,_query,_owner):
        # Only the actual native query from the current token's CA3 context.
        q=state.get('q');
        if q is None or q.numel()!=64 or not torch.isfinite(q).all():return None
        q=q.detach().cpu().contiguous().numpy().reshape(64)
        return PacketSet('native_ca3_context',(BranchPacket('native_ca3_context',0,1.,q),))
    C._language_token_components=components
    try:yield provider
    finally:C._language_token_components=orig

def run(root,seed):
    root=Path(root)
    for f,h in ASSETS.items():
        if sha256((root/'data/gpt2'/f).read_bytes()).hexdigest()!=h:raise RuntimeError('tokenizer pin')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    core=Flat(root,workers=1,cpu_threads=1,seed=seed,integration_config=IntegrationConfig(language_full_window=True),cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)))
        if core.spiking_language_loop.token_ids!=list(range(50257)):raise RuntimeError('full vocab absent')
        core.configure_online_learning(enabled=False)
        labels=tuple(np.random.default_rng(seed+781).permutation(['gold circle','silver square','stone triangle']))
        # Prospective role combinations and paraphrases; all targets absent from prompts.
        objects=['Alice','Boris','David'];relations=['carry','follow','guide']
        train=[(i,j,(i+j)%3) for i in range(3) for j in range(3) if j!=i]
        held=[(i,i,(2*i)%3) for i in range(3)]
        prompt=lambda i,j: f'Module {objects[i]} performs {relations[j]} in the garden. Report the badge.'
        rephrase=lambda i,j: f'In the garden, report the badge for {objects[i]} performing {relations[j]}.'
        pairs=[TokenizedDialogPair('blue-asap-source',core.encode_text(prompt(i,j)),core.encode_text(labels[y])) for i,j,y in train]
        for i,j,y in train+held:
            if set(core.encode_text(prompt(i,j)))&set(core.encode_text(labels[y])):raise RuntimeError('answer prompt leak')
            for s in (prompt(i,j),rephrase(i,j)):
                for token in core.encode_text(s):core.get_vec64(token)
        start=int(core.chemistry.tick)
        module=('spiking','hippocampus','dendritic','onset')
        for w in range(2):
            perm=np.random.default_rng(seed+500+w).permutation(len(pairs));schedule=[pairs[i] for _ in range(2) for i in perm]
            core.train_wave_with_neuromodulator_reward(schedule,wave_idx=w+1,training_modules=module)
        train_ticks=int(core.chemistry.tick)-start
        # All six acquired prompts (paraphrases) and three new combinations; no held adaptation.
        cases=[GenerationCase(f'{i}-{j}', 'known_combo_new_form' if (i,j,y) in train else 'new_combo',rephrase(i,j),(labels[y],)) for i,j,y in train+held]
        result={}; physical=0
        for name,mode in [('stop','stop'),('reread','reread'),('ca3_second_wave','hkb_tile'),('matched_sham','matched_sham')]:
            rows=[]; pre=capture_native_checkpoint(core)
            with actual_ca3(core) as provider:
                # scoped_refinement never examines the dummy prompt in this receiver: only native q is used.
                with scoped_refinement(core,provider,(0,2,4),mode,rows):
                    out=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=5000,max_seconds=240.,release_adaptation=False)
            if capture_native_checkpoint(core)!=pre:raise RuntimeError('checkpoint changed')
            # Keep raw score hashes and first/second receipts, but no massive 50k arrays in this summary.
            for row in rows:
                row.pop('full_scores',None)
                ids=row.pop('registered_ids',None)
                row['vocab_count']=len(ids) if ids is not None else None
                if ids is not None and ids!=list(range(50257)):raise RuntimeError('decoder vocabulary leak')
            result[name]={'eval':out,'native_windows':rows,'rollback':True};physical+=out['physical_ticks']
        return dict(seed=seed,baseline='b919dcfc3007c3cd91cf86ca89150c800b57f8ef',registered_vocab=50257,train_ticks=train_ticks,physical_ticks=train_ticks+physical,arms=result,qualification='fixed_CA3_context_wave, not adaptive/HKB route',torch=torch.__version__)
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--seed',type=int,required=True);a=p.parse_args();print(json.dumps(run(a.root,a.seed),indent=2))
