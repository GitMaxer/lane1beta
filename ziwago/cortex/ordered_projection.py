"""Opt-in ordered FP32 matvec for already gated PDSR blocks.

The four-way split is the observed arithmetic of the single-thread CPU
reference on our AVX2 host. It is not a BLAS guarantee. Qualify against
the target CPU before a CUDA run. Neither input selection nor synaptic
plasticity is part of this kernel.
"""
from functools import lru_cache

import torch


_SOURCE = r"""
extern "C" __global__ void ordered_dot(
    const float* x, const float* w, float* out, int rows, int k) {
    // Four consecutive lanes own one output row. Every lane in the
    // warp participates in both shuffles, including the last partial row.
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid >> 2;
    int lane = tid & 3;
    int full = k & ~3;
    float acc = 0.f;
    if (row < rows) {
        for (int j = lane; j < full; j += 4) {
            acc = __fadd_rn(acc, __fmul_rn(w[row*k+j], x[j]));
        }
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 2));
    if (row < rows && lane < 2 && (k & 2)) {
        int j = full + lane;
        acc = __fadd_rn(acc, __fmul_rn(w[row*k+j], x[j]));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 1));
    if (row < rows && lane == 0) {
        if (k & 1)
            acc = __fadd_rn(acc, __fmul_rn(w[row*k+k-1], x[k-1]));
        out[row] = acc;
    }
}
"""


def _validate(x, w):
    if (x.ndim != 2 or x.shape[0] != 1 or w.ndim != 2 or x.shape[1] != w.shape[1]
            or x.device != w.device or x.dtype != torch.float32 or w.dtype != torch.float32
            or x.layout!=torch.strided or w.layout!=torch.strided or x.is_neg() or w.is_neg()
            or not x.is_contiguous() or not w.is_contiguous()
            or w.numel() == 0 or w.numel() >= 2**31 or w.shape[0] >= 2**29):
        raise ValueError("Expected one contiguous FP32 input and a nonempty gated matrix")


def ordered_reference(x, w):
    """Portable reference, with a rounding boundary after every operation."""
    _validate(x,w)
    products = w * x
    n = x.size(1)
    acc = w.new_zeros((w.size(0),4))
    end = n - n % 4
    for j in range(0,end,4):
        acc.add_(products[:,j:j+4])
    pair = acc[:,:2] + acc[:,2:]
    if n & 2:
        pair.add_(products[:,end:end+2])
    y = pair[:,0] + pair[:,1]
    if n & 1:
        y.add_(products[:,-1])
    return y.unsqueeze(0)


@lru_cache(maxsize=8)
def _compile(ordinal):
    # The wheel ships a compiler, even on a host without nvcc or CUDA
    # headers. This small, header-free kernel only needs NVRTC and the
    # same module loader PyTorch uses for its CUDA kernels.
    import ctypes as ct
    from torch.cuda._utils import _cuda_load_module, _get_nvrtc_library

    with torch.cuda.device(ordinal):
        lib = _get_nvrtc_library()
        major,minor = torch.cuda.get_device_capability(ordinal)
        program = ct.c_void_p()
        def checked(status):
            if status:
                raise RuntimeError(f"NVRTC status {status} compiling ordered projection")
        checked(lib.nvrtcCreateProgram(ct.byref(program), _SOURCE.encode("ascii"),
                                       b"ordered_dot.cu", 0, None, None))
        try:
            options = (ct.c_char_p * 1)(f"--gpu-architecture=compute_{major}{minor}".encode())
            result = lib.nvrtcCompileProgram(program, len(options), options)
            size = ct.c_size_t()
            if result:
                checked(lib.nvrtcGetProgramLogSize(program, ct.byref(size)))
                log = ct.create_string_buffer(size.value)
                checked(lib.nvrtcGetProgramLog(program, log))
                raise RuntimeError(log.value.decode(errors="replace"))
            checked(lib.nvrtcGetPTXSize(program, ct.byref(size)))
            ptx = ct.create_string_buffer(size.value)
            checked(lib.nvrtcGetPTX(program, ptx))
        finally:
            checked(lib.nvrtcDestroyProgram(ct.byref(program)))
        return _cuda_load_module(ptx.value, ["ordered_dot"])["ordered_dot"]


def ordered_cuda(x,w):
    _validate(x,w)
    if not x.is_cuda or torch.version.hip or x.requires_grad or w.requires_grad:
        raise ValueError("Ordered matvec requires CUDA tensors with local learning")
    rows,k = w.shape
    with torch.cuda.device(x.device):
        kernel = _compile(x.device.index)
        out = w.new_empty((1,rows))
        kernel(grid=((rows+31)//32,1,1),block=(128,1,1),args=[x,w,out,rows,k])
    return out


def _same_bits(a, b):
    """Numerical equality is insufficient for exact rollback qualification."""
    return (a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
            and torch.equal(a.contiguous().view(torch.uint8),
                            b.contiguous().view(torch.uint8)))


def qualify(device, rows, width):
    """Check all remainder cases without changing the organism's RNG."""
    gen = torch.Generator(device="cpu").manual_seed(0)
    for k in sorted({1,2,3,4, *range(max(1,width-3),width+1)}):
        x = torch.randn((1,k),generator=gen)
        w = torch.randn((rows,k),generator=gen)
        if k >= 8 and rows >= 8:
            # Cancellation detects changes of grouping even when typical
            # random products happen to agree within one ULP.
            x[0,:8]=1
            w[:8].zero_()
            w[:8,:8].fill_diagonal_(1.)
            w[:8,0]=2**26
            w[:8,4]=-2**26
        ref = x @ w.t()
        expected = ordered_reference(x,w)
        if not _same_bits(ref, expected):
            raise RuntimeError(f"CPU dot order differs at {rows}x{k}, use host reduction")
        got = ordered_cuda(x.to(device),w.to(device)).cpu()
        if not _same_bits(got, expected):
            raise RuntimeError(f"Device reduction differs at {rows}x{k}")
