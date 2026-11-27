import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import ctypes,math,time
from task0_cal import load_phase,save_phase

N=10000

def worker(names,t,p,mode,chunk,index,locks,gate,done,times):
    sh=[SharedMemory(name=x) for x in names]
    costs=(ctypes.c_uint32*N).from_buffer(sh[0].buf)
    outputs=(ctypes.c_double*N).from_buffer(sh[1].buf)
    heads=(ctypes.c_int*p).from_buffer(sh[2].buf)
    tails=(ctypes.c_int*p).from_buffer(sh[3].buf)
    sin,cos,sqrt=math.sin,math.cos,math.sqrt
    active=0.
    def execute(ids):
        nonlocal active
        start=time.perf_counter()
        for i in ids:
            x=(i%1000+1)*.001
            for _ in range(costs[i]):x=sin(x)+cos(x)+sqrt(abs(x)+1.)
            outputs[i]=x
        active+=time.perf_counter()-start
    gate.wait()
    if mode=='STATIC_BLOCK':execute(range(N*t//p,N*(t+1)//p))
    elif mode=='STATIC_CYCLIC':execute(range(t,N,p))
    elif mode=='DYNAMIC_ATOMIC':
        while True:
            with index.get_lock():
                lo=index.value;index.value=min(N,lo+chunk)
            if lo>=N:break
            execute(range(lo,min(N,lo+chunk)))
    else:
        while True:
            with locks[t]:
                lo=heads[t];hi=min(tails[t],lo+8);heads[t]=hi
            if lo<hi:
                execute(range(lo,hi));continue
            # Read each peer backlog under its own lock, then recheck victim.
            victim=-1;backlog=0
            for v in range(p):
                if v==t:continue
                with locks[v]:remaining=tails[v]-heads[v]
                if remaining>backlog:victim=v;backlog=remaining
            if victim<0:break
            with locks[victim]:
                remaining=tails[victim]-heads[victim]
                hi=tails[victim];lo=hi-(remaining+1)//2
                tails[victim]=lo
            if lo<hi:
                # Transfer the stolen range to the empty local queue.
                with locks[t]:heads[t]=lo;tails[t]=hi
    times[t]=active
    done.wait()
    del costs,outputs,heads,tails
    for s in sh:s.close()

def measure(sh,p,mode,chunk=0):
    out=(ctypes.c_double*N).from_buffer(sh[1].buf)
    heads=(ctypes.c_int*p).from_buffer(sh[2].buf);tails=(ctypes.c_int*p).from_buffer(sh[3].buf)
    for i in range(N):out[i]=float('nan')
    for t in range(p):heads[t]=N*t//p;tails[t]=N*(t+1)//p
    index=mp.Value('i',0);locks=[mp.Lock() for _ in range(p)]
    gate,done=mp.Barrier(p+1),mp.Barrier(p+1);times=mp.Array('d',p)
    procs=[mp.Process(target=worker,args=([s.name for s in sh],t,p,mode,chunk,index,locks,gate,done,times)) for t in range(p)]
    for q in procs:q.start()
    start=time.perf_counter();gate.wait();done.wait();wall=time.perf_counter()-start
    for q in procs:q.join()
    if any(not math.isfinite(v) for v in out):raise RuntimeError('Missing task output')
    vals=list(times);result=list(out)
    row=dict(policy=mode,chunk=chunk,wall_seconds=wall,worker_active_seconds=vals,imbalance=max(vals)/(sum(vals)/p),checksum=sum(result))
    del out,heads,tails
    return row,result

def main():
    d,sid,p,log,prev=load_phase(4)
    heavy=2500+sid%1500;x=prev&0xffffffff;ids=set()
    while len(ids)<1000:
        x=(1664525*x+1013904223)&0xffffffff;ids.add(x%N)
    sh=[SharedMemory(create=True,size=s) for s in (4*N,8*N,4*p,4*p)]
    costs=(ctypes.c_uint32*N).from_buffer(sh[0].buf)
    rows=[];ref=None
    try:
        for i in range(N):costs[i]=heavy if i in ids else 15
        for mode,chunk in [('STATIC_BLOCK',0),('STATIC_CYCLIC',0),('DYNAMIC_ATOMIC',1),('DYNAMIC_ATOMIC',16),('DYNAMIC_ATOMIC',128),('WORK_STEALING',8)]:
            row,result=measure(sh,p,mode,chunk)
            if ref is None:ref=result
            if result!=ref:raise RuntimeError('Task outputs differ across policies')
            rows.append(row);print(row,flush=True)
    finally:
        del costs
        for s in sh:s.close();s.unlink()
    answer=f'Static blocks cannot redistribute unfinished heavy tasks, so the slowest block determines completion. Dynamic chunk=1 acquires the same global lock for every task. Work stealing uses local chunks of 8, then transfers half a victim backlog, reducing global contention and idle time when enough work remains. This does not guarantee a fixed imbalance bound for arbitrary nonpreemptive heavy tasks. Measured static block lambda={rows[0]["imbalance"]:.4f}, work stealing lambda={rows[-1]["imbalance"]:.4f}; wall times={rows[0]["wall_seconds"]:.4f} and {rows[-1]["wall_seconds"]:.4f} seconds.'
    save_phase(d,4,prev,rows[0]['wall_seconds'],rows[-1]['wall_seconds'],dict(tasks=N,heavy_count=len(ids),heavy_iterations=heavy,light_iterations=15,heavy_indices=sorted(ids),rows=rows,wall_time_unit='seconds'),answer)

if __name__=='__main__':mp.freeze_support();main()
