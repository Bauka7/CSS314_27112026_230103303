import ast
import json
import os

REQUIRED_FILES = [
    'harness.py', 'task0_cal.py', 'task1_coherence.py',
    'task2_barriers.py', 'task3_roofline_tgemm.py', 'task4_workstealing.py',
]

def build_submission():
    sid = int(input('Enter your numeric Student ID: ').strip())
    with open('results.json', 'r', encoding='utf-8') as f:
        telemetry = json.load(f)
    from harness import emit_verify_tag
    if telemetry['student_id'] != sid or telemetry['hardware']['P_log'] != (os.cpu_count() or 1):
        raise ValueError('Student ID or CPU count mismatch')
    prev=0
    for i in range(5):
        phase=f'PHASE{i}'
        m=telemetry['metrics'][phase]
        tag,state=emit_verify_tag(phase,sid,prev,*m['hash_inputs'])
        if m['previous_state']!=prev or m['state']!=state or telemetry['verify_hashes'][phase]!=tag:
            raise ValueError('Invalid chain: '+phase)
        prev=state
    for i in range(1,5):
        if not telemetry['answers'][f'Q{i}']:raise ValueError('Missing diagnostic answer')
    sources = {}
    for fname in REQUIRED_FILES:
        if not os.path.exists(fname):
            raise FileNotFoundError(f'Missing required script: {fname}')
        with open(fname, 'r', encoding='utf-8') as f:
            code = f.read()
        ast.parse(code)
        sources[fname] = code
    bundle = {'student_id':sid,'p_log_detected':os.cpu_count() or 1,'telemetry':telemetry,'sources':sources}
    out_name = f'submission_{sid}.json'
    with open(out_name, 'w', encoding='utf-8') as out:
        json.dump(bundle, out, indent=2)
    print(f'Created {out_name} successfully. Upload this file to Moodle.')

if __name__ == '__main__':
    build_submission()
