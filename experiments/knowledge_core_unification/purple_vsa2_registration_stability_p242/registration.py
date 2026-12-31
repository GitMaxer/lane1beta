"""Append-only normalization candidate; identical new columns, old bytes retained."""
import torch
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
@torch.no_grad()
def append_only(loop,token_ids):
    if not loop.learning_enabled:return
    new=[int(t) for t in dict.fromkeys(token_ids) if int(t) not in loop.token_to_col]
    if not new:return
    require_quiescent_prediction_credit(loop,'decoder vocabulary growth')
    if bool(getattr(loop,'freeze_vocab_growth',False)):raise RuntimeError('Vocabulary growth is frozen during internal warmup')
    provider=getattr(loop,'token_code_provider',None)
    if callable(provider):
        from ziwago.cognition.language.role_vsa import token_code_to_projector_column
        cols=[token_code_to_projector_column(provider(t),loop.d_features,scale=1.).to(loop.w_projector.device) for t in new];init=torch.stack(cols,dim=1)
    else:init=torch.randn(loop.d_features,len(new),generator=loop.generator)*.001
    init=init.to(loop.w_projector.device);init=init/init.norm(dim=0,keepdim=True).clamp_min(1e-12);start=len(loop.token_ids)
    for i,tid in enumerate(new,start):loop.token_to_col[tid]=i;loop.token_ids.append(tid)
    loop.w_projector=torch.cat((loop.w_projector,init),dim=1)
    if callable(provider):loop.token_vsa_initialized_count+=len(new)
