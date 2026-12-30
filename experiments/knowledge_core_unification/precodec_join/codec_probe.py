"""Fresh fixed actual native standalone temporal codec perturbation panel."""
import argparse,json,time,resource
from pathlib import Path
import torch
from torch.nn import functional as F
from precodec_audit import check_source,verify,stage_comparison,packet
from fixtures import make_row
SEEDS=(6413,6421,6427);ANGLES=(.00001,.001,.01,.05)

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);check_source(a.repo);rows=[];t=time.perf_counter()
    for seed in SEEDS:
        g=torch.Generator().manual_seed(seed)
        for i in range(32):
            q=F.normalize(torch.randn(64,generator=g),dim=0);u=torch.randn(64,generator=g);u=F.normalize(u-(u@q)*q,dim=0);base=make_row(q,source=f'{seed}:{i}:base',scope=f'{seed}:{i}:base');verify(base)
            for angle in ANGLES:
                x=F.normalize(q*__import__('math').cos(angle)+u*__import__('math').sin(angle),dim=0);row=make_row(x,source=f'{seed}:{i}:{angle}',scope=f'{seed}:{i}:{angle}');r=stage_comparison(base,row);base_input=packet(base['actual_role_vector'],(64,));new_input=packet(row['actual_role_vector'],(64,));base_token=packet(base['token_input'],(64,));new_token=packet(row['token_input'],(64,));rows.append(dict(seed=seed,pair=i,angle=angle,**r,input_l2=float((base_input.double()-new_input.double()).norm()),token_l2=float((base_token.double()-new_token.double()).norm()),changed_input_coordinates=int((base_input!=new_input).sum()),changed_token_coordinates=int((base_token!=new_token).sum()),encoded_raster_hamming=int((packet(base['encoded_raster'])!=packet(row['encoded_raster'])).sum())))
    a.out.write_text(json.dumps(dict(source='exact native standalone TTFS component',seeds=SEEDS,angles=ANGLES,rows=rows,wall_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False))
if __name__=='__main__':main()
