import json,hashlib,sys
from pathlib import Path
import numpy as np
import torch
import panel as rp
from relation_acquisition import A,AH,B,BH,EOS
from native_identity_map import identity_mask
from ziwago.organism.trainer_handoff import data_sha256

def gate(rows):
    return all(v['correct'] and v['finish']=='learned_eos' and v['preparation'][0]['bound']
               and len(v['rows'])==len(v['expected_ids'])
               and all(r['eventful']and r.get('target')==r['winner']and r.get('target_margin',0)>0 for r in v['rows'])
               for v in rows.values())

def feature(r):
    x=torch.tensor(r['feature'],dtype=torch.float32)
    assert data_sha256(x)==r['feature_sha'];return x

def run(path):
    raw=path.read_bytes();x=json.loads(raw);assert x['status']=='complete' and x['root_restored']
    panel={q.source_id:q for q in rp.source_panel()}
    out={}
    for mode,a in x['B_arms'].items():
        ev={'A6':x['A_evaluations']['A6'],**a['evaluations']}
        selected=None;gates=[];rows=[]
        for phase in ('B1','B3'):
            r=ev[phase];okay=gate({s:r[s]for s in A+B});gates.append(dict(phase=phase,train_only_gate=okay))
            if okay and selected is None:selected=phase
        for sid in A+AH+B+BH:
            q=panel[sid];v=[];prior=None
            for phase in ('A6','B1','B3'):
                z=ev[phase][sid];f=z['rows'][0]
                if not f['eventful']:kind='eventless'
                elif z['correct']:kind='complete'
                elif f['winner']==EOS:kind='immediate_eos'
                elif f.get('target')!=f['winner'] and any(r['winner']==f.get('target')for r in z['rows'][1:]):kind='prefix_intrusion_correct_content_later'
                elif f.get('target')!=f['winner']:kind='wrong_onset'
                else:kind='termination_or_later_error'
                g0=feature(f)if 'feature'in f else None
                if phase=='A6'and g0 is not None:
                    # Common A acquired under context-only, not identity factor for B identity.
                    prior=g0*identity_mask(len(g0),q.cue.role,q.context.literal,q.operation,q.cue.literal,'context_only').to(g0)
                elif g0 is not None:
                    phys=g0*identity_mask(len(g0),q.cue.role,q.context.literal,q.operation,q.cue.literal,mode).to(g0)
                else:phys=None
                cosine=None if phase=='A6'or g0 is None or prior is None else float(torch.nn.functional.cosine_similarity(prior[None,:],phys[None,:]))
                v.append(dict(phase=phase,kind=kind,first_target=f.get('target'),winner=f['winner'],
                              full_vocab_margin=f.get('target_margin'),target_minus_eos=f.get('target_minus_eos'),
                              physical_cosine_to_A6=cosine,output=z['output'],finish=z['finish'],ticks=z['ticks']))
            rows.append(dict(sid=sid,cohort='old'if sid in A+AH else'new',held=sid in AH+BH,observed_identity=q.cue.literal,context=q.context.literal,checkpoints=v))
        out[mode]=dict(train_only_gates=gates,retrospective_first_stop=selected,postgate_held_outcome=None if selected is None else dict(old=sum(ev[selected][s]['correct']for s in AH),new=sum(ev[selected][s]['correct']for s in BH)),rows=rows)
    return dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),arms=out)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2)+'\n')
