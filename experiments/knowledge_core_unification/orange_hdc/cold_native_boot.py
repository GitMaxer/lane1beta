"""Review-first exact fresh native cache/bootstrap from current source archive."""
import weakref,threading,time
from native_flat_scope import require,t_sha
from native_init_bundle import NativeInitBundle
from materialized_native_tdr import materialize
from fast_fold_lookup import lookup_fold
from tdr_compile_archive import load
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
def prepare(encoder,ids,path,expected):
    require(type(ids)is tuple and 0<len(ids)<=65536 and len(set(ids))==len(ids),'exact requested cold source token inventory')
    t=time.perf_counter();window=load(path,encoder,expected);loaded=time.perf_counter()-t
    try:
        require(window.ids==ids,'exact requested archive token order')
        b=object.__new__(NativeInitBundle);b.window=window;b.encoder=weakref.ref(encoder);b.tid=threading.get_ident();b.ids=ids;b.lookup={v:i for i,v in enumerate(ids)};b.closed=False;b.broken=False
        t=time.perf_counter();b.columns,n=lookup_fold(window,encoder);b.fold_s=time.perf_counter()-t;b.sha=data_sha256(b.columns);b._check(encoder)
        t=time.perf_counter();native=materialize(window,encoder);cache_s=time.perf_counter()-t;b._check(encoder)
        return b,native,dict(load_s=loaded,fold_s=b.fold_s,norm_groups=n,materialize_s=cache_s)
    except BaseException:window.close();raise
def apply_fresh(loop,encoder,bundle,cache):
    require(not loop.token_ids and not loop.token_to_col and loop.w_projector.shape==(516,0)and loop.token_vsa_initialized_count==0 and loop.learning_enabled and not loop.freeze_vocab_growth,'fresh empty native SLL only')
    require_quiescent_prediction_credit(loop,'cold archive bootstrap')
    require(cache.encoder is encoder and tuple(cache.token_ids)==bundle.ids,'exact staged native cache source/order')
    before=(loop.w_projector,loop.token_ids,loop.token_to_col,loop.token_vsa_initialized_count)
    try:
        bundle._check(encoder);n=bundle.apply(loop,encoder,bundle.ids);require(n==len(bundle.ids)and tuple(loop.token_ids)==bundle.ids,'exact full fresh vocabulary apply');bundle._check(encoder)
    except BaseException:
        loop.w_projector,loop.token_ids,loop.token_to_col,loop.token_vsa_initialized_count=before;raise
    return n
def apply_core(core,bundle,cache):
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    require(type(core)is Flat and not hasattr(core,'_tdr_index_cache')and core.vsa_encoder is cache.encoder,'fresh exact native owner cache')
    loop=core.spiking_language_loop;old=(loop.w_projector,loop.token_ids,loop.token_to_col,loop.token_vsa_initialized_count)
    try:
        count=apply_fresh(loop,core.vsa_encoder,bundle,cache);core._tdr_index_cache=cache
        require(core._tdr_index()is cache,'exact published original native cache')
    except BaseException:
        loop.w_projector,loop.token_ids,loop.token_to_col,loop.token_vsa_initialized_count=old
        if hasattr(core,'_tdr_index_cache'):delattr(core,'_tdr_index_cache')
        raise
    return count
