"""Restrict one native encoder writer by observed native onset and existing EOS credit."""
import torch
def direction(U,B,mode,onset,target,eos):
 if U.ndim!=2 or not torch.is_floating_point(U) or not torch.isfinite(U).all() or mode not in ('onset_only','continuation_only','eos_only','content_only'):raise ValueError('invalid native position credit')
 active=(target==eos and mode=='eos_only') or (target!=eos and ((mode=='onset_only' and onset) or (mode=='continuation_only' and not onset) or mode=='content_only'))
 out=U if active else torch.zeros_like(U)
 return out,dict(mode=mode,onset=onset,target=target,eos=eos,admitted=active,raw_norm=float(U.double().norm()),direction_norm=float(out.double().norm()))
