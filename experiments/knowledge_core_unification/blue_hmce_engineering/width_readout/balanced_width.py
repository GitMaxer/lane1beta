"""Prospective balanced nested E/T initializer control, no native owner needed."""
import torch
from readout_width_audit import native_loop,basis,sha,cosine,req
def balanced_initializer():
    base=native_loop(256);scale=native_loop(512)
    A=base.mesh_vector_encoder.detach().double()
    P,Q=scale.mesh_vector_encoder.detach().double().chunk(2,dim=0)
    # Rowwise orthogonal residual from the unmodified scale initializer. No
    # teacher, source, logits or data. Pair sums preserve canonical base E.
    D=(P-Q)*0.5
    aa=(A*A).sum(dim=1,keepdim=True);req(bool((aa>0).all()),"nonzero base E rows")
    D=D-(D*A).sum(dim=1,keepdim=True)/aa*A
    norms=D.norm(dim=1,keepdim=True);req(bool((norms>1e-10).all()),"nondegenerate fixed orthogonal residual")
    D=D/norms*(A.norm(dim=1,keepdim=True)*0.5)
    E=torch.cat((0.5*A+D,0.5*A-D),dim=0).to(torch.float32)
    T=base.temporal_encoder.detach().clone()
    sum_error=float((E[:256]+E[256:]-base.mesh_vector_encoder).abs().max())
    row_norm_error=float((E.norm(dim=1)-base.mesh_vector_encoder.norm(dim=1).repeat(2)/2**.5).abs().max())
    norm_ratio=float(E.norm()/scale.mesh_vector_encoder.norm())
    B=E.reshape(-1,128,256).sum(0)
    basis_error=float((B-basis(base)).abs().max())
    req(sum_error<2e-7 and row_norm_error<2e-6 and abs(norm_ratio-1)<.01 and basis_error<2e-6,"prospective matched balanced initialization")
    return E,T,dict(pair_sum_max_abs_error=sum_error,row_norm_match_max_abs_error=row_norm_error,E_norm_ratio_to_native512=norm_ratio,binding_basis_max_abs_error=basis_error,base_basis_cosine=cosine(B,basis(base)),
                    residual_norm=float(D.norm()),balanced_E_SHA=sha(E),base_T_SHA=sha(T),native512_E_SHA=sha(scale.mesh_vector_encoder),native512_T_SHA=sha(scale.temporal_encoder),source_or_teacher_used=False)
