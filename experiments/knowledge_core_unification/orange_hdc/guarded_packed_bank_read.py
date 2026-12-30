"""Experimental fixed CPU actual native no-credit read, source proof independent."""
import torch
from native_flat_scope import require,t_sha
from native_synaptic_bank import ExactSynapticBank,BankPermit
from cached_native_synaptic_bank import reconstructed_sha
from packed_bank_scores import packed_scores
from ziwago.cortex.spiking_language import without_prediction_credit,_PREDICTIONS

def read(bank,key,permit,supplier,out,native_predict=None):
    require(type(bank)is ExactSynapticBank and torch.__version__=='2.6.0+cpu' and torch.get_num_threads()==1,'qualified fixed isolated CPU profile')
    require(native_predict is None or callable(native_predict),'fixed actual original predictor')
    bank._base();loop=bank.loop
    require(not bank.active and loop not in _PREDICTIONS and type(permit)is BankPermit and permit.owner is loop
            and type(key)is str and permit.key==key and type(permit.source_id)is str and permit.source_id
            and type(permit.revision)is int and permit.revision>=0 and type(permit.raw_sha)is str and len(permit.raw_sha)==64
            and type(permit.fact_digest)is str and len(permit.fact_digest)==64 and permit.scope is not None and supplier() is permit,
            'exact current readonly source scope')
    record=bank.banks.get(key)
    if record is None:cols=torch.empty(0,dtype=torch.int64);values=torch.empty((516,0),dtype=torch.float32)
    else:
        cols,values,pins=record
        require(t_sha(cols)==pins[0]and t_sha(values)==pins[1]and reconstructed_sha(bank.base,cols,values)==pins[2],
                'exact current private absolute W receipt')
    before=loop.export_dynamic_state_dict()
    bank.active=True
    try:
        require(supplier() is permit,'revoked source before native predict')
        with without_prediction_credit(loop):
            base_scores=loop.predict(out,loop.token_ids) if native_predict is None else native_predict(out,loop.token_ids)
        feature=loop.decoder_input(loop.last_features).to(bank.base)
        z=packed_scores(feature,bank.base,cols,values,16,base_scores)
        require(supplier() is permit and loop not in _PREDICTIONS and bank.banks.get(key)is record,'revoked/changed source after native predict')
        bank._base()
        if record is not None:require(t_sha(cols)==pins[0]and t_sha(values)==pins[1],'private receipt changed after native predict')
    except BaseException:
        if loop in _PREDICTIONS:_PREDICTIONS.pop(loop)
        loop.load_dynamic_state_dict(before)
        raise
    finally:bank.active=False
    return z
