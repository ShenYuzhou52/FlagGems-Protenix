"""Global attention on PPU with both native TF32 rounding boundaries in one kernel."""
import triton
import triton.language as tl
from flag_gems.ops.tf32_precision import round_tf32_rne


@triton.jit
def attention(q, k, v, mask, out, weights, H:tl.constexpr, M:tl.constexpr, N:tl.constexpr,
              D:tl.constexpr, QS:tl.constexpr, KS:tl.constexpr, VS:tl.constexpr, MS:tl.constexpr,
              FQ:tl.constexpr, FK:tl.constexpr, HAS:tl.constexpr, BOOL:tl.constexpr, CAUSAL:tl.constexpr,
              R:tl.constexpr, C:tl.constexpr, VCOL:tl.constexpr,
              QTF:tl.constexpr=True, VTF:tl.constexpr=True, SAVE:tl.constexpr=True):
    bh = tl.program_id(1)
    b, h = bh//H, bh%H
    i = tl.program_id(0)*R + tl.arange(0,R)
    j = tl.arange(0,C)
    dk = tl.arange(0,32)
    scores = tl.full((R,C),0,tl.float32)
    for it in range(tl.cdiv(D,32)):
        d = it*32 + dk
        x = tl.load(q+b*QS[0]+h*QS[1]+i[:,None]*QS[2]+d[None,:]*QS[3],
                    (i[:,None]<M)&(d[None,:]<D),0.)
        y = tl.load(k+b*KS[0]+h*KS[1]+d[:,None]*KS[3]+j[None,:]*KS[2],
                    (d[:,None]<D)&(j[None,:]<N),0.)
        scores += tl.dot(round_tf32_rne(x*FQ,QTF),round_tf32_rne(y*FK,QTF),allow_tf32=QTF)
    if HAS:
        bias = tl.load(mask+b*MS[0]+h*MS[1]+i[:,None]*MS[2]+j[None,:]*MS[3],
                       (i[:,None]<M)&(j[None,:]<N),0.)
        if BOOL:
            scores = tl.where(bias,scores,-float("inf"))
        else:
            scores += bias
    scores = tl.where(j[None,:]<N,scores,-float("inf"))
    if CAUSAL:
        scores = tl.where(i[:,None]>=j[None,:],scores,-float("inf"))
    largest = tl.max(scores,axis=1)
    exp = tl.exp(scores-largest[:,None])
    prob = exp/tl.sum(exp,axis=1)[:,None]
    prob = tl.where(largest[:,None]==-float("inf"),0.,prob)
    if SAVE:
        tl.store(weights+bh*M*N+i[:,None]*N+j[None,:],prob,(i[:,None]<M)&(j[None,:]<N))
    d_out = tl.arange(0,VCOL)
    value = tl.load(v+b*VS[0]+h*VS[1]+j[:,None]*VS[2]+d_out[None,:]*VS[3],
                    (j[:,None]<N)&(d_out[None,:]<D),0.)
    result = tl.dot(round_tf32_rne(prob,VTF),round_tf32_rne(value,VTF),allow_tf32=VTF)
    tl.store(out+bh*M*D+i[:,None]*D+d_out[None,:],result,(i[:,None]<M)&(d_out[None,:]<D))
