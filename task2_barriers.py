import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import ctypes, math, time
from harness import run_benchmark
from task0_cal import load_phase,save_phase

def worker(name,t,p,n,rounds,gate,done,bar,stop):
    shm=SharedMemory(name=name)
    out=(ctypes.c_double*(2*p)).from_buffer(shm.buf)
    sin,cos,sqrt=math.sin,math.cos,math.sqrt
    start,end=n*t//p,n*(t+1)//p
    k_red=math.ceil(2500*p*math.log2(p+1))
    while True:
        gate.wait()
        if stop.value:break
        serial=0.;acc=0.
        for r in range(rounds):
            for i in range(start,end):
                x=(i%1000+1)*.001
                for k in range(25):
                    x=sin(x)+cos(x)+sqrt(abs(x)+1.)
                acc+=x
            bar.wait()
            if t==0:
                ts=time.perf_counter_ns()
                x=0.
                for k in range(k_red):x+=sin(k*.001)+cos(k*.001)
                serial+=(time.perf_counter_ns()-ts)/1e6
                acc+=x
            bar.wait()
        out[t]=acc;out[p+t]=serial
        done.wait()
    del out;shm.close()

def measure(p,n,rounds):
    shm=SharedMemory(create=True,size=16*p)
    out=(ctypes.c_double*(2*p)).from_buffer(shm.buf)
    gate,done,bar=mp.Barrier(p+1),mp.Barrier(p+1),mp.Barrier(p)
    stop=mp.Value('b',False)
    procs=[mp.Process(target=worker,args=(shm.name,t,p,n,rounds,gate,done,bar,stop)) for t in range(p)]
    for q in procs:q.start()
    serial=[]
    def trial():
        gate.wait();done.wait();serial.append(out[p])
    try:
        s=run_benchmark(trial)
        ss=sorted(serial[-7:])[3]
        return dict(p=p,n=n,median_ms=s.median_ms,iqr_ms=s.iqr_ms,serial_ms=ss)
    finally:
        stop.value=True;gate.wait()
        for q in procs:q.join()
        del out;shm.close();shm.unlink()

def main():
    d,sid,phys,log,prev=load_phase(2)
    rounds=4+((sid^prev)%5);n=1_000_000+sid%50000
    strong=[];weak=[]
    for p in range(1,log+1):
        a=measure(p,n,rounds);strong.append(a);print('Strong',a,flush=True)
        b=measure(p,p*180000,rounds);weak.append(b);print('Weak',b,flush=True)
    for a,b in zip(strong,weak):
        p=a['p'];a['speedup']=strong[0]['median_ms']/a['median_ms'];a['efficiency']=a['speedup']/p
        b['efficiency']=weak[0]['median_ms']/b['median_ms'];b['alpha']=b['serial_ms']/b['median_ms'];b['gustafson']=p-b['alpha']*(p-1)
    deltas=[strong[i]['speedup']-strong[i-1]['speedup'] for i in range(1,log)]
    cross=next((i+2 for i,v in enumerate(deltas) if v<0),None)
    if cross is None and deltas:cross=deltas.index(min(deltas))+2
    drop=strong[phys-1]['efficiency']-strong[phys]['efficiency'] if phys<log else None
    answer=f'Strong time behaves approximately as R*(a*N/p+b*p*log2(p+1)+barrier overhead). The shrinking map term eventually loses to reduction and synchronization costs. Empirical crossover p={cross}; efficiency drop from physical cores to the next logical worker={drop}. SMT siblings share execution resources; hybrid cores can differ in throughput. Gustafson uses increasing total work, so scaled speedup may keep growing while strong scaling falls, but growth is not guaranteed when alpha increases. Measured endpoint scaled speedup={weak[-1]["gustafson"]:.4f}.'
    save_phase(d,2,prev,strong[-1]['speedup'],weak[-1]['gustafson'],dict(rounds=rounds,strong=strong,weak=weak,crossover=cross,efficiency_drop=drop,marginal_speedups=deltas),answer)

if __name__=='__main__':mp.freeze_support();main()
