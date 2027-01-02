"""Small actual native bank allocation/merge CPU no-op unit check; not generation."""
import inspect,textwrap,types,json
import torch
from ziwago.cognition.language.parts import banks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.organism.trainer_handoff import data_sha256 as sha
src=textwrap.dedent(inspect.getsource(banks.ReadoutBanks._imprint_ca3_pole))
old='torch.tensor([float(f_mod)], dtype=torch.float32)';new='torch.tensor([float(f_mod)], dtype=torch.float32, device=query.device)'
assert src.count(old)==2
ns=dict(vars(banks));exec(src.replace(old,new),ns);fn=ns['_imprint_ca3_pole'];patched=fn.__func__ if isinstance(fn,staticmethod)else fn
def owner():
 return types.SimpleNamespace(w_ca3_attractors=torch.empty((0,64)),w_ca3_sdr=torch.empty((0,2048)),w_ca3_salience=torch.empty((0,)),sdr_column_usage=torch.ones(2048),_compute_cortical_sdr2048=ReadoutMath.compute_cortical_sdr2048)
a,b=owner(),owner()
g=torch.Generator().manual_seed(7);q1=torch.nn.functional.normalize(torch.randn(64,generator=g),dim=0);q2=torch.nn.functional.normalize(torch.randn(64,generator=g),dim=0)
receipt=[]
for q,x,y,m in [(q1,[9,15],[40],1.2),(q1,[9,19],[40],1.1),(q2,[22],[41],1.5)]:
 r1=banks.ReadoutBanks._imprint_ca3_pole(a,q,x,y,m);r2=patched(b,q,x,y,m)
 names=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')
 assert r1==r2 and all(torch.equal(getattr(a,k),getattr(b,k))for k in names)
 receipt.append({'pole':r1,'exact':True,'hashes':{k:sha(getattr(a,k))for k in names}})
print(json.dumps(receipt,indent=2))
