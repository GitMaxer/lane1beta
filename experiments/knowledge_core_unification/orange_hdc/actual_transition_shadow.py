"""Passive exact native observed-score compact-base comparator."""
import torch,time
from native_flat_scope import require,t_sha
from transition_base_scores import compact,private_scores
class ActualTransitionBase:
    def __init__(self,core):
        self.core=core;loop=core.spiking_language_loop;self.loop=loop;self.tokens=tuple(loop.token_ids);require(len(self.tokens)==50257 and loop.token_to_col=={t:i for i,t in enumerate(self.tokens)},'exact original native full token inventory')
        self.base=compact(loop.w_projector);self.base_sha=t_sha(self.base);self.original_W_sha=t_sha(loop.w_projector)
    def audit(self,values):
        loop=self.core.spiking_language_loop;require(loop is self.loop and tuple(loop.token_ids)==self.tokens and t_sha(self.base)==self.base_sha,'exact immutable initial transition source and actual owner')
        W=loop.w_projector;require(W.shape==(516,50257)and W.dtype==torch.float32 and W.device.type=='cpu'and W.is_contiguous(),'current actual native full W geometry')
        t=time.perf_counter();current=t_sha(W);changed=(W[:128].view(torch.int32)!=0).any(0)|(W[384:].view(torch.int32)!=0).any(0)|(W[128:384].view(torch.int32)!=self.base.view(torch.int32)).any(0);cols=torch.where(changed)[0].contiguous()
        if len(cols)>4096:
            return dict(status='refused_capacity',changed_columns=len(cols),current_W=current,initial_W=self.original_W_sha,no_native_return=True)
        vv=W[:,cols].contiguous().clone();cp=t_sha(cols);vp=t_sha(vv);prep=time.perf_counter()-t;rows=[]
        for sid,z in values.items():
            for r in z['rows']:
                if 'feature'not in r:continue
                f=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(f)==r['feature_sha'],'actual observed native score feature proof')
                t=time.perf_counter();ref=f@W;native=time.perf_counter()-t;require(t_sha(ref)==r['scores_sha'],'independent observed actual native full score parity')
                t=time.perf_counter();got=private_scores(f,self.base,cols,vv,16);speed=time.perf_counter()-t
                rows.append(dict(source=sid,position=r['position'],eventful=r['eventful'],exact=bool(torch.equal(ref.view(torch.int32),got.view(torch.int32))),different=int((ref.view(torch.int32)!=got.view(torch.int32)).sum()),native_s=native,compact_s=speed,source_score_sha=r['scores_sha']))
        t=time.perf_counter();require(loop.w_projector is W and t_sha(W)==current and t_sha(cols)==cp and t_sha(vv)==vp and t_sha(self.base)==self.base_sha,'exact actual owner/current W and compact sidecar unchanged');final_check=time.perf_counter()-t
        require(rows,'actual observed native feature score receipts')
        return dict(status='complete',initial_W=self.original_W_sha,current_W=current,changed_columns=len(cols),logical_base_bytes=self.base.numel()*self.base.element_size(),logical_private_bytes=cols.numel()*cols.element_size()+vv.numel()*vv.element_size(),full_W_bytes=W.numel()*W.element_size(),prepare_s=prep,final_check_s=final_check,rows=rows,no_native_return=True)
