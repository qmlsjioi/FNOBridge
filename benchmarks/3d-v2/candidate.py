import math

import torch
import triton
import triton.language as tl

from direct_forward import Direct
import benchmark_fnobridge_3d_forward as base


@triton.jit
def _unpack_and_zero(full, packed, B:tl.constexpr, C:tl.constexpr, D:tl.constexpr,
                     H:tl.constexpr, W:tl.constexpr, KD:tl.constexpr, KH:tl.constexpr,
                     KW:tl.constexpr, TM:tl.constexpr, TC:tl.constexpr):
    v=tl.program_id(0)*TM+tl.arange(0,TM)
    c=tl.program_id(1)*TC+tl.arange(0,TC)
    b=tl.program_id(2)
    d=v//(H*W)
    h=(v//W)%H
    w=v%W
    dh=d>=D-KD
    hh=h>=H-KH
    p=(((2*dh.to(tl.int32)+hh.to(tl.int32))*KD + tl.where(dh,d-(D-KD),d))*KH + tl.where(hh,h-(H-KH),h))*KW+w
    keep=((d<KD)|dh)&((h<KH)|hh)&(w<KW)&(v<D*H*W)
    x=tl.load(packed+(p[:,None]*B+b)*C+c[None,:],keep[:,None]&(c[None,:]<C),0)
    tl.store(full+(b*C+c[None,:])*(D*H*W)+v[:,None],x,(v[:,None]<D*H*W)&(c[None,:]<C))


@triton.jit
def _direct_product(x, weight, y, B:tl.constexpr, I:tl.constexpr, O:tl.constexpr,
                    D:tl.constexpr,H:tl.constexpr,W:tl.constexpr,KD:tl.constexpr,
                    KH:tl.constexpr,KW:tl.constexpr,MP:tl.constexpr, OC:tl.constexpr):
    # One tile of frequency-specific matrix products; weights shared across all batches.
    p=tl.program_id(0)*MP+tl.arange(0,MP)
    o=tl.program_id(1)*OC+tl.arange(0,OC)
    b=tl.program_id(2)
    band=p//(KD*KH*KW)
    d=(p//(KH*KW))%KD + (band//2)*(D-KD)
    h=(p//KW)%KH+(band%2)*(H-KH)
    w=p%KW
    v=(d*H+h)*W+w
    valid=p<4*KD*KH*KW
    rr=tl.full((MP,OC),0,tl.float32)
    ii=tl.full((MP,OC),0,tl.float32)
    for i in tl.static_range(I):
        xi=((b*I+i)*(D*H*W)+v)*2
        xr=tl.load(x+xi,valid,0)
        xj=tl.load(x+xi+1,valid,0)
        wo=((p[:,None]*I+i)*O+o[None,:])*2
        mask=valid[:,None]&(o[None,:]<O)
        wr=tl.load(weight+wo,mask,0)
        wi=tl.load(weight+wo+1,mask,0)
        rr=tl.fma(xr[:,None],wr,rr)
        rr=tl.fma(-xj[:,None],wi,rr)
        ii=tl.fma(xj[:,None],wr,ii)
        ii=tl.fma(xr[:,None],wi,ii)
    yo=((b*O+o[None,:])*(D*H*W)+v[:,None])*2
    mask=valid[:,None]&(o[None,:]<O)
    tl.store(y+yo,rr,mask)
    tl.store(y+yo+1,ii,mask)


@triton.jit
def _reduce_product(x,weight,y,B:tl.constexpr,I:tl.constexpr,O:tl.constexpr,
                    D:tl.constexpr,H:tl.constexpr,W:tl.constexpr,KD:tl.constexpr,
                    KH:tl.constexpr,KW:tl.constexpr,PRUNED:tl.constexpr,
                    CI:tl.constexpr,CO:tl.constexpr):
    p=tl.program_id(0)
    i=tl.arange(0,CI)
    o=tl.arange(0,CO)
    band=p//(KD*KH*KW)
    d=(p//(KH*KW))%KD + (band//2)*(D-KD)
    h=(p//KW)%KH+(band%2)*(H-KH)
    w=p%KW
    if PRUNED:
        v=(w*D+d)*H+h
        span=KW*D*H
    else:
        v=(d*H+h)*W+w
        span=D*H*W
    wo=((p*I+i[:,None])*O+o[None,:])*2
    mask=(i[:,None]<I)&(o[None,:]<O)
    wr=tl.load(weight+wo,mask,0)
    wi=tl.load(weight+wo+1,mask,0)
    for b in tl.static_range(B):
        off=((b*I+i)*span+v)*2
        xr=tl.load(x+off,i<I,0)
        xi=tl.load(x+off+1,i<I,0)
        real=tl.sum(tl.fma(xr[:,None],wr,-xi[:,None]*wi),axis=0)
        imag=tl.sum(tl.fma(xr[:,None],wi,xi[:,None]*wr),axis=0)
        out=((b*O+o)*span+v)*2
        tl.store(y+out,real,o<O)
        tl.store(y+out+1,imag,o<O)


@triton.jit
def _narrow_scatter(full,packed,B:tl.constexpr,C:tl.constexpr,D:tl.constexpr,H:tl.constexpr,
                    KD:tl.constexpr,KH:tl.constexpr,KW:tl.constexpr,M:tl.constexpr,NC:tl.constexpr):
    v=tl.program_id(0)*M+tl.arange(0,M)
    c=tl.program_id(1)*NC+tl.arange(0,NC)
    b=tl.program_id(2)
    w=v//(D*H)
    d=v//H%D
    h=v%H
    dh=d>=D-KD
    hh=h>=H-KH
    p=(((2*dh.to(tl.int32)+hh.to(tl.int32))*KD+tl.where(dh,d-(D-KD),d))*KH+tl.where(hh,h-(H-KH),h))*KW+w
    keep=((d<KD)|dh)&((h<KH)|hh)&(w<KW)
    val=tl.load(packed+(p[:,None]*B+b)*C+c[None,:],keep[:,None]&(c[None,:]<C),0)
    tl.store(full+(b*C+c[None,:])*(KW*D*H)+v[:,None],val,(v[:,None]<KW*D*H)&(c[None,:]<C))

class Candidate(Direct):
    def __init__(self,s,x,weight,skip,bias,old_name,candidate):
        super().__init__(s,x,weight,skip,bias,old_name)
        self.candidate=candidate
        self.async_skip='overlap' in candidate
        self.fused_scatter='scatter' in candidate
        self.reduce=candidate=='reduce'
        self.direct_product='product' in candidate and not self.prune
        self.branch_stream=torch.cuda.Stream() if self.async_skip else None
        self.branch_start=torch.cuda.Event() if self.async_skip else None
        self.branch_done=torch.cuda.Event() if self.async_skip else None

    def run_skip(self):
        if self.use_bmm:
            torch.bmm(self.skip_matrix,self.x_matrix,out=self.skip_result)
        else:
            torch.ops.aten.cudnn_convolution.out(self.x,self.skip_weight,[0]*3,[1]*3,[1]*3,
                    1,False,True,False,out=self.skip)

    def run(self):
        s=self.s
        if self.async_skip:
            main=torch.cuda.current_stream()
            self.branch_start.record(main)
            self.branch_stream.wait_event(self.branch_start)
            with torch.cuda.stream(self.branch_stream):
                self.run_skip()
                self.branch_done.record(self.branch_stream)
        self.fwd.run(self.x,self.xfull)
        if self.reduce:
            if self.prune:
                self.transpose_width(self.xfull,self.narrow_x,True)
                self.fdh.run(self.narrow_x,self.narrow_x)
                x, y = self.narrow_x, self.narrow_y
            else:
                x, y = self.xfull, self.yfull
            y.zero_()
            _reduce_product[(s.p,)](torch.view_as_real(x),torch.view_as_real(self.weight),
                torch.view_as_real(y),s.batch,s.cin,s.cout,s.depth,s.height,self.wf,s.kd,s.kh,s.kw,
                self.prune,triton.next_power_of_2(s.cin),triton.next_power_of_2(s.cout),num_warps=4)
            if self.prune:
                self.idh.run(self.narrow_y,self.narrow_y,True)
                self.transpose_width(self.yfull,self.narrow_y,False)
        elif self.direct_product:
            self.yfull.zero_()
            grid=(triton.cdiv(s.p,8),triton.cdiv(s.cout,32),s.batch)
            _direct_product[grid](torch.view_as_real(self.xfull),torch.view_as_real(self.weight),
                                  torch.view_as_real(self.yfull),s.batch,s.cin,s.cout,s.depth,s.height,
                                  self.wf,s.kd,s.kh,s.kw,8,32,num_warps=4)
        else:
            if self.prune:
                self.transpose_width(self.xfull,self.narrow_x,True)
                self.fdh.run(self.narrow_x,self.narrow_x)
                self.copy_dh(self.narrow_x,self.xp,True)
            else:
                self.copy_modes(self.xfull,self.xp,True)
            torch.bmm(self.xp,self.weight,out=self.yp)
            if self.prune:
                if self.fused_scatter:
                    n=s.kw*s.depth*s.height
                    _narrow_scatter[(triton.cdiv(n,64),triton.cdiv(s.cout,8),s.batch)](
                        self.narrow_y.view(torch.int64),self.yp.view(torch.int64),s.batch,s.cout,
                        s.depth,s.height,s.kd,s.kh,s.kw,64,8)
                else:
                    self.narrow_y.zero_()
                    self.copy_dh(self.narrow_y,self.yp,False)
                self.idh.run(self.narrow_y,self.narrow_y,True)
                self.transpose_width(self.yfull,self.narrow_y,False)
            elif self.fused_scatter:
                n=s.depth*s.height*self.wf
                _unpack_and_zero[(triton.cdiv(n,64),triton.cdiv(s.cout,8),s.batch)](
                    self.yfull.view(torch.int64),self.yp.view(torch.int64),s.batch,s.cout,s.depth,s.height,
                    self.wf,s.kd,s.kh,s.kw,64,8)
            else:
                self.yfull.zero_()
                self.copy_modes(self.yfull,self.yp,False)
        self.inv.run(self.yfull,self.spectral)
        if self.async_skip:
            main.wait_event(self.branch_done)
        else:
            self.run_skip()
        n=self.output.numel()
        base._join[(triton.cdiv(n,256),)](self.spectral,self.skip,self.bias,self.output,n,
                    math.prod(s.spatial),s.cout,self.inv_scale,256,num_warps=4)
        return self.output
