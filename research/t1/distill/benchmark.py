"""CPU benchmark. Each model starts in a fresh interpreter for each pass."""
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import statistics as st
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
T1 = HERE.parent
MODELS = Path(os.environ.get('T1_OUT', HERE)).resolve()
T4 = T1 / 'colab-67864f6b6c8c'
SMALL = ['control', 'hard_teacher', 'student', 'extra']
sys.path.insert(0, str(T1))
sys.path.insert(0, str(T1.parents[1] / 'src'))


def worker(name):
    if name == 'teacher':
        from predict import Predictor
        from model import BASE
        checkpoint = T4 / 't1.safetensors'
        predict = Predictor(checkpoint)
        files = [checkpoint, BASE/'model.safetensors', BASE/'encoder/config.json',
                 *list((BASE/'tokenizer').glob('*.json'))]
    elif name == 'regex':
        from parsebench.hardware import HardwareProfile
        from parsebench.recommender import _extract_intents, _intent_summary
        hw = HardwareProfile(ram_gb=16)
        files = []

        def predict(query):
            s = _intent_summary(_extract_intents(query, hw))
            return {k: sorted(s[k]) if k=='languages' else s[k] for k in ('languages','docs','priority','where')}
    else:
        from student import Student
        files = [MODELS / f'{name}.json']
        predict = Student(files[0])
    print(json.dumps(predict('Қазақша шот-фактуралар, интернет жоқ')), flush=True)
    queries = json.loads(sys.stdin.readline())
    for q in queries[:5]:
        predict(q)
    predictions, latency = [], []
    for q in queries:
        start = time.perf_counter_ns()
        pred = predict(q)
        latency.append((time.perf_counter_ns() - start)/1e6)
        predictions.append(pred)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(predictions=predictions, times=latency,
                          peak_mib=peak/(1024**2 if sys.platform=='darwin' else 1024),
                          assets_bytes=sum(p.stat().st_size for p in files))))


def run_once(name, queries):
    start = time.perf_counter_ns()
    with subprocess.Popen([sys.executable, __file__, name], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, env=dict(os.environ, HF_HUB_OFFLINE='1')) as proc:
        first = proc.stdout.readline()
        cold_ms = (time.perf_counter_ns()-start)/1e6
        if not first:
            raise RuntimeError(f'{name} failed at startup')
        stdout, _ = proc.communicate(json.dumps(queries)+'\n', timeout=180)
        if proc.returncode:
            raise RuntimeError(f'{name} failed')
    return dict(cold_ms=cold_ms, **json.loads(stdout))


def main():
    from data import read, FIELDS
    from evaluate import metrics, digest
    training = json.loads((MODELS/'training.json').read_text())
    if digest(T4/'t1.safetensors') != training['teacher_sha256']:
        raise ValueError('Wrong teacher weights')
    for name in SMALL:
        if digest(MODELS/f'{name}.json') != training[name]['sha256']:
            raise ValueError(name)
    tests = {'test':read(T1/'test.jsonl'), 'legacy':read(T1.parent/'t1_queries.jsonl')}
    rows = tests['test'] + tests['legacy']
    for r in rows:
        r['gold'] = {f:r['gold'][f] for f in FIELDS}
        r['gold']['languages'].sort()
    names = ['regex', 'teacher', *SMALL]
    summary = dict(platform=platform.platform(), python=platform.python_version(), runs=3)
    records = {name:[] for name in names}
    queries = [r['query'] for r in rows]
    for run in range(3):
        for name in names[2*run:]+names[:2*run]:
            trial = run_once(name, queries)
            for row, pred in zip(rows, trial.pop('predictions'), strict=True):
                if run and row[name] != pred:
                    raise ValueError('Predictions changed across runs')
                row[name] = pred
            records[name].append(trial)
            print(name, run+1, 'p50', round(st.median(trial['times']),4), 'ms', flush=True)
    for split, items in tests.items():
        for r, baseline in zip(items, read(T4/f'{split}.predictions.jsonl'), strict=True):
            if r['id'] != baseline['id'] or r['teacher'] != baseline['model'] or r['regex'] != baseline['regex']:
                raise ValueError('Baseline changed at '+r['id'])
        (MODELS/f'{split}.predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items))
    for name, trials in records.items():
        lat = sorted(t for r in trials for t in r['times'])
        rec = dict(p50_ms=round(st.median(lat),4),p95_ms=round(lat[int(.95*len(lat))],4),
                   peak_mib=round(st.median(r['peak_mib'] for r in trials),2),
                   cold_ms=round(st.median(r['cold_ms'] for r in trials),2),assets_bytes=trials[0]['assets_bytes'])
        for k, items in tests.items():
            rec[k] = metrics(items,name)
            rec[k]['missed_local_ids'] = [r['id'] for r in items if r['gold']['where']=='local' and r[name]['where']!='local']
            rec[k]['by_lang_exact'] = {lang:metrics([r for r in items if r['query_lang']==lang],name)['exact']
                                       for lang in ('ru','kk','en','mix')}
        print(name,rec)
        summary[name] = rec
    for file, data in [('cpu_trials',records),('comparison',summary)]:
        (MODELS/(file+'.json')).write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    if len(sys.argv)==2:
        worker(sys.argv[1])
    else:
        main()
