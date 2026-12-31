import json,torch
from hashlib import sha256
from test_nightlab_10_language_credit import owner,present,digest
from ziwago.cortex.spiking_language import _PREDICTIONS
def h(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
for pop in (False,True):
 c,l=owner(population=pop)
 d0=digest(c);out=present(c);s=l.predict(out,l.token_ids);d1=digest(c);receipt=l in _PREDICTIONS;u=l.learn(out,1,l.token_ids)
 print(json.dumps(dict(pop=pop,before=d0,prediction=d1,scores=h(s),receipt=receipt,updated=bool(u['updated']),after=digest(c),W=h(l.w_projector),physical_ticks=int(c.chemistry.tick)),sort_keys=True))
