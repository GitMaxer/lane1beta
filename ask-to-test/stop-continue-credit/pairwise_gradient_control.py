"""Independent derivative check on real observed native score pairs, not a native run."""
import gzip,json,math,torch
from pathlib import Path
root=Path(__file__).parent
p=root/'seed109-sgd.jsonl.gz';rows=[json.loads(l)for l in gzip.open(p,'rt')];out=[]
for r in rows:
 if r['stage']!='actual_stop_continue_credit' or r['stop']:continue
 a=torch.tensor([r['raw_score_target'],r['raw_score_eos']],dtype=torch.float64,requires_grad=True)
 loss=torch.nn.functional.softplus(a[1]-a[0]);negative=-torch.autograd.grad(loss,a)[0];formula=torch.sigmoid(a[1]-a[0]).detach()
 assert torch.allclose(negative,torch.stack((formula,-formula)),atol=1e-14,rtol=1e-14)
 pe=r['eos_prob_fp64'];pt=math.exp(-r['target_nll_fp64']);n=r['source_proposed_norm']/(r['gain']*r['x_norm']);h=float(formula);aug=(n*n+2*h*(1-pt+pe)+2*h*h)**.5;out.append({'ticks':r['ticks'],'source_native_target':r['target'],'native_raw_eos_minus_target':float((a[1]-a[0]).detach()),'native_eos_CE_error':r['eos_signed_ce_error'],'pairwise_negative_gradient':negative.tolist(),'expected_energy_scaled_eos_error':(-pe-h)*n/aug,'hypothetical_only':True})
print(json.dumps({'cases':out,'scope':'Autograd algebra on actual recorded scores only, not prospective native behavior.'},indent=2))
