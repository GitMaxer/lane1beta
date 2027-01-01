"""Exact fresh native projector provisioning, leave original lazy TDR cache absent."""
import weakref,threading,time
from native_flat_scope import require
from native_init_bundle import NativeInitBundle
from fast_fold_lookup import lookup_fold
from tdr_compile_archive import load
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
def prepare(encoder,ids,path,expected):
    require(type(ids)is tuple and 0<len(ids)<=65536 and len(set(ids))==len(ids),'exact cold source tokens')
    t=time.perf_counter();window=load(path,encoder,expected);loaded=time.perf_counter()-t
    try:
        require(window.ids==ids,'exact cold source token order')
        b=object.__new__(NativeInitBundle);b.window=window;b.encoder=weakref.ref(encoder);b.tid=threading.get_ident();b.ids=ids;b.lookup={v:i for i,v in enumerate(ids)};b.closed=False;b.broken=False
        t=time.perf_counter();b.columns,n=lookup_fold(window,encoder);b.fold_s=time.perf_counter()-t;b.sha=data_sha256(b.columns);b._check(encoder)
        return b,dict(load_s=loaded,fold_s=b.fold_s,norm_groups=n)
    except BaseException:window.close();raise
def apply(loop,encoder,bundle):
    require(not loop.token_ids and not loop.token_to_col and loop.w_projector.shape==(516,0)and loop.token_vsa_initialized_count==0 and loop.learning_enabled and not loop.freeze_vocab_growth,'fresh empty native SLL only')
    require_quiescent_prediction_credit(loop,'cold projector vocabulary bootstrap')
    before=(loop.w_projector,loop.token_ids,loop.token_to_col,loop.token_vsa_initialized_count)
    try:
        bundle._check(encoder);count=bundle.apply(loop,encoder,bundle.ids);require(count==len(bundle.ids)and tuple(loop.token_ids)==bundle.ids,'exact requested full native source vocabulary');bundle._check(encoder)
    except BaseException:
        loop.w_projector,loop.token_ids,loop.token_to_col,loop.token_vsa_initialized_count=before;raise
    return count
def apply_core(core,bundle):
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    require(type(core)is Flat and not hasattr(core,'_tdr_index_cache')and bundle.encoder()is core.vsa_encoder,'fresh actual native owner without TDR cache')
    count=apply(core.spiking_language_loop,core.vsa_encoder,bundle)
    require(not hasattr(core,'_tdr_index_cache'),'original native lazy cache remains absent')
    return count
