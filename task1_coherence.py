import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import ctypes
from harness import run_benchmark
from task0_cal import load_phase, save_phase

M=20_000_000
MASK=(1<<64)-1
LCG=6364136223846793005

def worker(name, t, p, mode, batch, gate, done, stop, sink):
    shm=SharedMemory(name=name)
    a=(ctypes.c_uint64*1024).from_buffer(shm.buf)
    count=M//p+(t<M%p)
    while True:
        gate.wait()
        if stop.value: break
        acc=t+1
        if mode=='PACKED_RW' or (mode=='ASYMMETRIC_1W_MR' and t==0):
            for _ in range(count):
                acc=(a[t]*LCG+1)&MASK
                a[t]=acc
        elif mode=='ASYMMETRIC_1W_MR':
            for _ in range(count):
                acc=(acc+a[t])&MASK
        else:
            slot=t*8
            for start in range(0,count,batch):
                for _ in range(min(batch,count-start)):
                    acc=(acc*LCG+1)&MASK
                a[slot]=acc
        sink[t]=acc
        done.wait()
    del a
    shm.close()

def measure(p, mode, batch):
    shm=SharedMemory(create=True,size=8192)
    a=(ctypes.c_uint64*1024).from_buffer(shm.buf)
    gate,done=mp.Barrier(p+1),mp.Barrier(p+1)
    stop=mp.Value('b',False)
    sink=mp.Array('Q',p,lock=False)
    procs=[mp.Process(target=worker,args=(shm.name,t,p,mode,batch,gate,done,stop,sink)) for t in range(p)]
    for q in procs:q.start()
    def trial():
        for i in range(1024):a[i]=i+1
        gate.wait();done.wait()
    try:
        s=run_benchmark(trial)
        return dict(p=p,layout=mode,median_ms=s.median_ms,iqr_ms=s.iqr_ms,throughput_mops=M/(s.median_ms*1000))
    finally:
        stop.value=True;gate.wait()
        for q in procs:q.join()
        del a;shm.close();shm.unlink()

def main():
    d,sid,phys,log,prev=load_phase(1)
    if log>128:raise ValueError('8192-byte buffer supports at most 128 padded workers')
    batch=8+((sid^prev)%25)
    ps={phys,log};p=1
    while p<=log:ps.add(p);p*=2
    rows=[]
    for p in sorted(ps):
        for mode in ('PACKED_RW','ASYMMETRIC_1W_MR','PADDED_BATCHED'):
            r=measure(p,mode,batch);rows.append(r);print(r,flush=True)
    def timing(mode,p):return next(r['median_ms'] for r in rows if r['layout']==mode and r['p']==p)
    for r in rows:
        p=r['p'];speed=timing(r['layout'],1)/r['median_ms'];r['speedup']=speed
        r['karp_flatt']=(1/speed-1/p)/(1-1/p) if p>1 else None
    m1=timing('PACKED_RW',phys);m2=timing('PADDED_BATCHED',phys)
    answer=('A writer needs exclusive ownership of its cache line. Its stores invalidate shared copies held by readers, which must fetch the line again even though they never store. Packed writers additionally compete for exclusive ownership. With 64-byte lines only slots 0–7 share the writer line; readers beyond that line do not directly suffer its invalidations. Python loop costs and scheduling can also affect the observed ratio.')
    save_phase(d,1,prev,m1,m2,dict(batch=batch,operations=M,rows=rows,coherence_ratio=m1/m2),answer)

if __name__=='__main__':mp.freeze_support();main()
