"""CPU dense-fallback block coordinates: exact native forward and updates."""
import copy
import pytest
import torch
from ziwago.cortex.moe_cortex import BlockSparse32x32Connector,export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

class Reference(BlockSparse32x32Connector):
    # Independent old block-coordinate assembly, same GEMM.
    def forward(self,x):
        if x.dim()==1:x=x.unsqueeze(0)
        w=self.block_weights.to(x)
        r=(torch.arange(self.n_blocks_post)[:,None,None,None]*self.block_size+torch.arange(self.block_size)[None,None,None,:]).expand_as(w)
        c=(self.col_indices[:,:,None,None]*self.block_size+torch.arange(self.block_size)[None,None,:,None]).expand_as(w)
        d=torch.zeros(self.n_post,self.n_pre,dtype=x.dtype,device=x.device)
        d.index_put_((r.reshape(-1),c.reshape(-1)),w.reshape(-1),accumulate=True)
        self.last_execution_mode='DENSE_GEMM_FALLBACK';self.last_active_tiles=self.n_blocks_post*self.n_blocks_pre;self.last_flop_efficiency=0.
        return x@d.t()

def owner_pair(n_pre,n_post,block,k,dtype,case):
    a=BlockSparse32x32Connector(n_pre,n_post,block,k,crossover_density=0.,seed=19);b=BlockSparse32x32Connector(n_pre,n_post,block,k,crossover_density=0.,seed=19)
    a.block_weights=a.block_weights.to(dtype)
    a.block_weights[0,0,0,0]=-0.
    if case=='duplicate':a.col_indices[0,1]=a.col_indices[0,0]
    if case=='negative':a.col_indices[0,0]=-1
    if case=='nonfinite':a.block_weights[0,0,0,1]=float('nan')
    if case=='grad':a.block_weights.requires_grad_(True)
    for key,value in vars(a).items():setattr(b,key,copy.deepcopy(value))
    return a,b

@pytest.mark.parametrize('shape,case,dtype',[
 ((512,512,32,12),'ordinary',torch.float32),((1024,1024,32,24),'ordinary',torch.float32),((512,768,32,12),'ordinary',torch.float64),
 ((512,512,32,12),'duplicate',torch.float32),((512,512,32,12),'negative',torch.float32),((512,512,32,12),'nonfinite',torch.float32),
 ((512,512,32,12),'ordinary',torch.bfloat16),((512,512,32,12),'ordinary',torch.float16),((512,512,32,12),'grad',torch.float32),((32,32,32,1),'ordinary',torch.float32)])
@pytest.mark.parametrize('batch',[1,3])
def test_actual_connector_forward_exact_receipts(shape,case,dtype,batch):
    a,b=owner_pair(*shape,dtype,case)
    g=torch.Generator().manual_seed(7);x=torch.randn(batch,shape[0],generator=g).to(dtype);x[:,0]=-0.
    u,v=a.forward(x),Reference.forward(b,x)
    assert torch.equal(u.detach().contiguous().view(torch.uint8),v.detach().contiguous().view(torch.uint8))
    assert data_sha256(export_runtime_tree(a))==data_sha256(export_runtime_tree(b))
    if case=='grad':
        u.sum().backward();v.sum().backward()
        assert torch.equal(a.block_weights.grad,b.block_weights.grad)


def test_dense_connector_reuses_no_stale_weight_or_index_cache():
    a,b=owner_pair(512,512,32,12,torch.float32,'ordinary');g=torch.Generator().manual_seed(11);x=torch.randn(1,512,generator=g)
    for i in range(4):
        if i==1:
            for o in (a,b):o.block_weights.data[0,0,0,0]=.5
        if i==2:
            for o in (a,b):o.col_indices[0]=o.col_indices[0].roll(1)
        if i==3:
            for o in (a,b):o.local_stdp_step(x,x.clamp(0,1),f_mod=.4)
        assert torch.equal(a.forward(x).view(torch.uint8),Reference.forward(b,x).view(torch.uint8))
        assert data_sha256(export_runtime_tree(a))==data_sha256(export_runtime_tree(b))


@pytest.fixture
def isolated_rng():
    import random,numpy as np
    saved=(random.getstate(),np.random.get_state(),torch.get_rng_state())
    try:yield
    finally:random.setstate(saved[0]);np.random.set_state(saved[1]);torch.set_rng_state(saved[2])


def test_actual_moe_dense_connector_path_ordinary_native_ticks_exact(isolated_rng):
    from unittest.mock import patch
    from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
    from test_wave40_router_telemetry import context
    import random,numpy as np
    from ziwago.cortex.moe_cortex import load_runtime_tree
    torch.manual_seed(19);random.seed(19);np.random.seed(19)
    a=SparselyGatedCorticalMoE(2,512,64,seed=19,collect_telemetry=True)
    for c in a.columns:
        c.pyr.cfg.stochastic=False;c.pyr.cfg.c_m=.1
        c.w_ff.w_slow.fill_(2.);c.w_ff.mask.fill_(True);c.w_ff.enable_block_sparse=False
    for i,edge in enumerate(a.inter_column_32x32):
        a.inter_column_32x32[edge]=BlockSparse32x32Connector(512,512,32,12,crossover_density=0.,seed=40+i)
    snap=export_runtime_tree(a);initial=data_sha256(snap);orig=BlockSparse32x32Connector.forward
    routes=([0,1],[0,1],[0,1]);rows=[];counts=[]
    rng = torch.get_rng_state()
    for method in (Reference.forward,orig):
        torch.set_rng_state(rng)
        load_runtime_tree(a,snap,_remove_missing_attributes=True)
        assert data_sha256(export_runtime_tree(a))==initial
        calls=[];receipt=[]
        def observe(con,x):
            calls.append(x.shape);return method(con,x)
        with patch.object(BlockSparse32x32Connector,'forward',observe):
            for i,ids in enumerate(routes,1):
                out=a.step(torch.ones(64)*.1,organism_context=context(tick=i,zone_atp=torch.full((2,),.9),zone_ado=torch.full((2,),.1)),learn=False,route_lock_ids=ids)
                receipt.append((data_sha256(export_runtime_tree(out)),data_sha256(export_runtime_tree(a))))
        counts.append(len(calls));rows.append(receipt)
    assert counts[0]==counts[1]>0 and rows[0]==rows[1]
    load_runtime_tree(a,snap,_remove_missing_attributes=True);assert data_sha256(export_runtime_tree(a))==initial


@pytest.mark.parametrize('n,k,dtype,case,expected',[(512,12,torch.float32,'ordinary',True),(512,12,torch.float32,'duplicate',False),(512,12,torch.bfloat16,'ordinary',False),(256,6,torch.float32,'ordinary',False)])
def test_guarded_dense_dispatch_matches_measured_cpu_scope(n,k,dtype,case,expected):
    a,b=owner_pair(n,n,32,k,dtype,case);x=torch.ones(1,n,dtype=dtype)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        y=a.forward(x)
    ops={k.key for k in trace.key_averages()}
    assert ('aten::scatter_add_' in ops)==expected
    assert ('aten::index_put_' in ops)==(not expected)
    assert torch.equal(y.view(torch.uint8),Reference.forward(b,x).view(torch.uint8))


def test_actual_cpu_amp_and_deterministic_context_dense_exact():
    a,b=owner_pair(512,512,32,12,torch.float32,'ordinary');x=torch.randn(3,512,generator=torch.Generator().manual_seed(4))
    old=torch.are_deterministic_algorithms_enabled();warn=torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            v=Reference.forward(b,x);u=a.forward(x)
        assert u.dtype==v.dtype==torch.bfloat16 and torch.equal(u.view(torch.uint8),v.view(torch.uint8))
        assert data_sha256(export_runtime_tree(a))==data_sha256(export_runtime_tree(b))
    finally:torch.use_deterministic_algorithms(old,warn_only=warn)
