import os, json, time, math
from harness import emit_verify_tag

def load_phase(n):
    with open('results.json', encoding='utf-8') as f:
        d = json.load(f)
    if d['hardware']['P_log'] != (os.cpu_count() or 1):
        raise RuntimeError('Logical CPU count changed')
    return d, d['student_id'], d['hardware']['P_phys'], d['hardware']['P_log'], d['metrics'][f'PHASE{n-1}']['state']

def save_phase(d, n, prev, m1, m2, metrics, answer=None):
    name = f'PHASE{n}'
    tag, state = emit_verify_tag(name, d['student_id'], prev, m1, m2)
    for k in range(n, 5):
        d['metrics'].pop(f'PHASE{k}', None)
        d['verify_hashes'].pop(f'PHASE{k}', None)
        d['answers'].pop(f'Q{k}', None)
    metrics.update(state=state, hash_inputs=[m1,m2], previous_state=prev)
    d['metrics'][name] = metrics
    d['verify_hashes'][name] = tag
    if answer is not None:
        d['answers'][f'Q{n}'] = answer
    with open('results.json', 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=2)
    print(tag, flush=True)

def main():
    sid = int(input('Student ID: '))
    hw = {'CPU_Model': input('CPU model: ').strip(), 'P_phys': int(input('Physical cores: ')), 'P_log': os.cpu_count() or 1}
    for key in ('CacheLine_B','L1d_KB','L2_KB','L3_KB'):
        hw[key] = int(input(key + ': '))
    if not 1 <= hw['P_phys'] <= hw['P_log']:
        raise ValueError('Invalid physical core count')
    print(hw, flush=True)
    clock = time.perf_counter_ns
    stamps = [clock() for _ in range(2_000_000)]
    deltas = [b-a for a,b in zip(stamps, stamps[1:])]
    m1 = sum(deltas)/len(deltas)
    deltas.sort()
    m2 = deltas[math.ceil(.99*len(deltas))-1]
    print('Mean interval ns:', m1, 'p99 interval ns:', m2)
    d = dict(student_id=sid,hardware=hw,metrics={},verify_hashes={},answers={})
    save_phase(d,0,0,m1,m2,dict(mean_latency_ns=m1,p99_jitter_ns=m2,calls=len(stamps)))

if __name__ == '__main__':
    main()
