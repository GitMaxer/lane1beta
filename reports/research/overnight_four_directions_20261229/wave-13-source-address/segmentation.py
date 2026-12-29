"""Recompute the actually admitted frozen source reference from alternate byte tokens."""
import json,random,argparse
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER,_worker_bpe_state
from layout import exact,raw
from detail import detail_residual
from drift import local
from probe import sha,PIN
def run(a,seed):
    r=json.loads((a.dir/f'struct_{seed}.json').read_text())['result']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;h=c.life.hippo.episodic
    vocab,_,_=_worker_bpe_state()
    out=[]
    for owner in r['rows']:
        txt=owner['source'];b=b' '+txt.encode();canonical=exact(' '+txt)
        alt=[vocab[_GPT2_BYTE_ENCODER[x]] for x in b]
        assert raw(c._id_to_token_raw,alt)==raw(c._id_to_token_raw,canonical)==b
        native=c.compute_stimulus_vec64(c.encode_text(txt))
        x,_=detail_residual(c,canonical,native);y,_=detail_residual(c,alt,native)
        xx=local(h,x,.5,0.,0.)['cue'];yy=local(h,y,.5,0.,0.)['cue']
        assert sha(xx)==owner['refs']['detail']['cue_sha'] and sha(x)==owner['refs']['detail']['q_sha']
        # Literal raw BPE control: same bytes, changed token segmentation.
        p=c.compute_stimulus_vec64(canonical);q=c.compute_stimulus_vec64(alt)
        pp=local(h,p,.5,0.,0.)['cue'];qq=local(h,q,.5,0.,0.)['cue']
        out.append(dict(seed=seed,i=owner['i'],canonical_tokens=len(canonical),alternate_tokens=len(alt),
                        detail_q_equal=sha(x)==sha(y),detail_cue_equal=sha(xx)==sha(yy),actual_owner_ref_equal=sha(yy)==owner['refs']['detail']['cue_sha'],
                        raw_q_equal=sha(p)==sha(q),raw_cue_equal=sha(pp)==sha(qq)))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);r=[v for seed in (155,156) for v in run(a,seed)]
    (a.dir/'segmentation.json').write_text(json.dumps(r,indent=2)+'\n')
    print({k:sum(v[k] for v in r) for k in ('detail_q_equal','detail_cue_equal','actual_owner_ref_equal','raw_q_equal','raw_cue_equal')})
