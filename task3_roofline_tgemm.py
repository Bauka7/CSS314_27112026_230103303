import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import ctypes, math
from harness import run_benchmark
from task0_cal import load_phase,save_phase

BYTES=64_000_000
FLOPS=80_000_000

def worker(names,t,p,mode,n,bs,gate,done,stop):
    sh=[SharedMemory(name=x) for x in names]
    if mode=='BW':
        src,dst=sh[0].buf,sh[1].buf
        lo,hi=BYTES*t//p,BYTES*(t+1)//p
        src[lo:hi]=bytes([t%256])*(hi-lo)
    elif mode=='COMPUTE':
        sink=(ctypes.c_double*p).from_buffer(sh[0].buf)
    else:
        A,B,C=[(ctypes.c_double*(n*n)).from_buffer(x.buf) for x in sh]
        lo,hi=n*t//p,n*(t+1)//p
    while True:
        gate.wait()
        if stop.value:break
        if mode=='BW':dst[lo:hi]=src[lo:hi]
        elif mode=='COMPUTE':
            a,b,c,d,e,f,g,h,i,j,k,l,m,o,q,r=[float(v+1) for v in range(16)]
            for _ in range(FLOPS//32):
                a=a*.999999+1.;b=b*.999999+1.;c=c*.999999+1.;d=d*.999999+1.
                e=e*.999999+1.;f=f*.999999+1.;g=g*.999999+1.;h=h*.999999+1.
                i=i*.999999+1.;j=j*.999999+1.;k=k*.999999+1.;l=l*.999999+1.
                m=m*.999999+1.;o=o*.999999+1.;q=q*.999999+1.;r=r*.999999+1.
            sink[t]=a+b+c+d+e+f+g+h+i+j+k+l+m+o+q+r
        elif mode=='NAIVE_IJK':
            for i in range(lo,hi):
                for j in range(n):
                    s=0.
                    for k in range(n):s+=A[i*n+k]*B[j*n+k]
                    C[i*n+j]=s
        elif mode=='INTERCHANGED_IKJ':
            for i in range(lo,hi):
                for j in range(n):C[i*n+j]=0.
                for k in range(n):
                    a=A[i*n+k]
                    for j in range(n):C[i*n+j]+=a*B[j*n+k]
        else:
            for i in range(lo,hi):
                for j in range(n):C[i*n+j]=0.
            for ii in range(lo,hi,bs):
                for jj in range(0,n,bs):
                    for kk in range(0,n,bs):
                        for i in range(ii,min(ii+bs,hi)):
                            for j in range(jj,min(jj+bs,n)):
                                s=C[i*n+j]
                                for k in range(kk,min(kk+bs,n)):s+=A[i*n+k]*B[j*n+k]
                                C[i*n+j]=s
        done.wait()
    if mode=='BW':del src,dst
    elif mode=='COMPUTE':del sink
    else:del A,B,C
    for x in sh:x.close()

def measure(sh,p,mode,n=0,bs=0):
    gate,done=mp.Barrier(p+1),mp.Barrier(p+1);stop=mp.Value('b',False)
    procs=[mp.Process(target=worker,args=([x.name for x in sh],t,p,mode,n,bs,gate,done,stop)) for t in range(p)]
    for q in procs:q.start()
    def trial():gate.wait();done.wait()
    try:return run_benchmark(trial)
    finally:
        stop.value=True;gate.wait()
        for q in procs:q.join()

def release(sh):
    for x in sh:x.close();x.unlink()

def main():
    d,sid,p,log,prev=load_phase(3)
    sh=[SharedMemory(create=True,size=BYTES) for _ in range(2)]
    try:s=measure(sh,p,'BW');bw=2*BYTES/(s.median_ms*1e6)
    finally:release(sh)
    sh=[SharedMemory(create=True,size=8*p)]
    try:c=measure(sh,p,'COMPUTE');compute=p*FLOPS/(c.median_ms*1e6)
    finally:release(sh)
    ridge=compute/bw;print('BW GB/s',bw,'Compute GFLOP/s',compute,'Ridge',ridge,flush=True)
    n=240+((sid^prev)%33);sh=[SharedMemory(create=True,size=8*n*n) for _ in range(3)]
    A,B,C=[(ctypes.c_double*(n*n)).from_buffer(x.buf) for x in sh]
    rows=[];ref=None
    try:
        for i in range(n*n):A[i]=((i*17+sid)%101)/101.;B[i]=((i*31+sid)%103)/103.
        for mode,bs in [('NAIVE_IJK',0),('INTERCHANGED_IKJ',0)]+[('TILED_CLAMPED',b) for b in (8,16,24,32,48,64,96)]:
            stats=measure(sh,p,mode,n,bs)
            if ref is None:ref=list(C)
            err=max(abs(x-y) for x,y in zip(C,ref))
            if err>=1e-9:raise RuntimeError(f'GEMM accuracy failed: {err}')
            row=dict(variant=mode,bs=bs,median_ms=stats.median_ms,iqr_ms=stats.iqr_ms,gflops=2*n**3/(stats.median_ms*1e6),max_error=err,working_set_bytes=24*bs*bs if bs else None,intensity=bs/12 if bs else None)
            rows.append(row);print(row,flush=True)
    finally:
        del A,B,C;release(sh)
    best=max(rows[2:],key=lambda r:r['gflops'])
    hw=d['hardware'];answer=f'For C=A*B^T, IJK traverses both input rows contiguously in k; IKJ traverses B with stride N and repeatedly updates C, which can reduce locality. Measured IJK={rows[0]["gflops"]:.5f}, IKJ={rows[1]["gflops"]:.5f} GFLOP/s. Best BS={best["bs"]} uses nominal {best["working_set_bytes"]} bytes versus reported L1d={hw["L1d_KB"]} KiB and L2={hw["L2_KB"]} KiB (check whether per-core or aggregate). Its estimated intensity={best["intensity"]:.4f} versus ridge={ridge:.4f}. Python overhead, cache sharing and tile loop overhead also affect the optimum; these are empirical Python ceilings, not native hardware peak.'
    save_phase(d,3,prev,rows[1]['gflops'],best['gflops'],dict(n=n,bandwidth_gbs=bw,compute_gflops=compute,ridge_point=ridge,bandwidth_median_ms=s.median_ms,compute_median_ms=c.median_ms,rows=rows,best=best),answer)

if __name__=='__main__':mp.freeze_support();main()
