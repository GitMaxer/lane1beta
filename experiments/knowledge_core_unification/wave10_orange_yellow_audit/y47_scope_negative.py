"""Detached mock showing why transient research stamp is not live authority."""
from types import SimpleNamespace
from pathlib import Path
import sys,json
import torch
from population_gain import GatedPopulationGain
x=torch.ones(516,dtype=torch.float32)
leaf=object();state={'current':True}
scope=SimpleNamespace(_selected=((1,leaf),),resolve_selected=lambda core,index:leaf)
q=SimpleNamespace(event=SimpleNamespace(source_id='literal'),source_scope=scope,core=object(),selected=SimpleNamespace(authority=True,receipt=SimpleNamespace(row=0)),fact_permit=object(),lease=object())
writer=SimpleNamespace(writer_active=False,leaf_current=lambda sid:state['current'],row_current=lambda row:state['current'],current_fact=lambda sid,permit:state['current'])
loop=SimpleNamespace(decoder_axis=None,architecture_id='test',ARCHITECTURE='test',d_features=516,last_spike_nonzero=True,cortical_features=lambda out:x,decoder_input=lambda v:v)
receipts=[];hook=GatedPopulationGain(writer,q,q,loop,0.,receipts.append)
hook.features(SimpleNamespace(language_onset=True));state['current']=False
result=hook.decoder(x)
# Assert observed defect, not desired behaviour. Current source receipt revoked after feature hop, same stale lease remains non-None.
assert receipts[-1]['authorized'] is True and torch.count_nonzero(result[384:512]).item()==0
r=dict(scope='detached mock sequential revocation between feature and decoder calls; not observed in donor native run',current_fact=False,current_row=False,current_leaf=False,decoder_still_authorized=receipts[-1]['authorized'],population_nonzero=int(torch.count_nonzero(result[384:512])),required='same-hop owner and revocable source/fact/row/lease revalidation before decoder and transpose, fail closed or exact stock')
Path(sys.argv[1]).write_text(json.dumps(r,indent=2)+'\n');print(r)
