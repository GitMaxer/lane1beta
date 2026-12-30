"""Independent archived native read/width geometry; no new generation."""
import argparse,hashlib,json
from pathlib import Path
import torch
import torch.nn.functional as F
import panel as rp
from native_flat_scope import require,t_sha
from shared_pins import PINNED
from native_identity_map import identity_mask
from relation_acquisition import A,AH,EOS
from verify_native_map import inspect_query
from bpe_input import BPECodec
from native_width_preflight import SEED,WIDTHS,BASES,MODES
BLOCKS={'afferent':(0,64),'history':(64,128),'binding':(128,384),'population':(384,512),'rates':(512,516)}
def verify(path,assets):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete' and x['seed']==SEED and tuple(x['widths'])==WIDTHS and tuple(x['bases'])==BASES and tuple(x['modes'])==MODES and tuple(x['sources'])==A+AH and x['source_pins']==PINNED,'fixed terminal source inventory')
    require(x['asset_sha']=={n:hashlib.sha256((assets/n).read_bytes()).hexdigest()for n in ('vocab.json','merges.txt')},'exact BPE assets')
    panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());codec=BPECodec(assets);keys=[f'{w}:{b}:{m}'for w in WIDTHS for b in BASES for m in MODES];require(list(x['arms'])==keys,'fixed complete arm order')
    result={};vectors={};basis={};rows={}
    for key in keys:
        a=x['arms'][key];o=x['owners'][str(a['width'])];require(a['status']=='complete' and a['read_root_restored'] and a['stock_root_restored'] and o['restored'] and a['W']==o['W'],'exact read and pristine restoration')
        if a['basis']=='stock':require(a['E']==o['stock_E'] and a['T']==o['stock_T'] and a['root']==o['root'],'exact untreated initial root')
        E=torch.tensor(a['effective_basis'],dtype=torch.float32);require(E.shape==(128,256) and t_sha(E)==a['effective_basis_sha'],'effective basis receipt');basis[key]=E
        require(tuple(a['evaluations'])==A+AH,'fixed read order')
        sums=dict(queries=0,eventful=0,features=0,score_rows=0,frame_ticks=0,projection_exact=0,score_replay_exact=0,winner_replay_exact=0,query_ticks=0)
        vectors[key]={}
        for s,q in a['evaluations'].items():
            ids=codec.tokens(panel[s].raw)[0];target=codec.tokens(truth[s]['response'].encode())[0];require(tuple(q['preparation'][0]['actual_source_ids'])==ids and q['preparation'][0]['source_policy']=='source_only' and tuple(q['expected_ids'])==target+(EOS,) and all(i not in ids for i in target),'independent source/target proof')
            _,f,c,t=inspect_query(q);sums['queries']+=1;sums['features']+=f;sums['score_rows']+=c;sums['frame_ticks']+=t;sums['query_ticks']+=q['ticks']
            r=q['rows'][0];v=torch.tensor(r['feature'],dtype=torch.float32)
            if not r['eventful']:continue
            rec=a['map_receipts'][s];require(rec['admitted']>0,'actual source admitted')
            mask=identity_mask(516,rec['role'],rec['literal_context'],rec['operation'],rec['applied_identity'],'context_only').float();require(t_sha(mask)==rec['mask_sha'],'actual source mask')
            u=v*mask;z=torch.cat((u[:64],torch.zeros(64)))@E;ref=F.normalize(z.square()if a['mode']=='raw_square'else z.abs(),dim=0)
            require(torch.equal(ref.view(torch.int32),u[128:384].view(torch.int32)),'actual ONSET projected binding formula')
            sums['eventful']+=1;sums['projection_exact']+=1;sums['score_replay_exact']+=int(r['score_replay_exact']);sums['winner_replay_exact']+=int(r['winner_replay_exact']);vectors[key][s]=u
            rows[key,s]=r
        result[key]=sums
    def compare(ka,kb):
        zs=[]
        for s in A+AH:
            if s not in vectors[ka] or s not in vectors[kb]:continue
            a,b=vectors[ka][s],vectors[kb][s]
            zs.append(dict(source=s,block_l2={k:float((a[l:r]-b[l:r]).double().norm())for k,(l,r)in BLOCKS.items()},same_winner=rows[ka,s]['winner']==rows[kb,s]['winner'],same_frame_ticks=rows[ka,s]['frame_ticks']==rows[kb,s]['frame_ticks']))
        return dict(a=ka,b=kb,compared=len(zs),effective_basis_max=float((basis[ka]-basis[kb]).abs().max()),rows=zs)
    pair_width=[compare(f'{WIDTHS[0]}:{b}:{m}',f'{WIDTHS[1]}:{b}:{m}')for b in BASES for m in MODES]
    pair_onset=[compare(f'{w}:{b}:raw_square',f'{w}:{b}:absolute_linear')for w in WIDTHS for b in BASES]
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),owners=x['owners'],arms=result,pair_width=pair_width,pair_onset=pair_onset,no_training=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--assets',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(verify(a.source,a.assets),indent=2)+'\n')
