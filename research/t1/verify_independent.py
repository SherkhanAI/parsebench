"""Независимая проверка T1: свой подсчёт, свои пробы. Запуск из research/t1 (импорт model/predict/student)."""
import json, sys, time, resource, statistics as st
sys.path.insert(0, '.'); sys.path.insert(0, 'distill')
from pathlib import Path
from parsebench.hardware import profile_hardware
from parsebench.recommender import _extract_intents, _intent_summary

rd = lambda f: [json.loads(l) for l in open(f) if l.strip()]
SETS = {'test96': rd('test.jsonl'), 'legacy72': rd('../t1_queries.jsonl'), 'probe48(new)': rd(sys.argv[1])}
F = ('languages', 'docs', 'priority', 'where')
hw = profile_hardware()

def regex(q):
    i = _extract_intents(q, hw); i.pop('_found'); return _intent_summary(i)

def evaluate(name, fn):
    res = {}
    for sname, rows in SETS.items():
        ok = {f: 0 for f in F}; exact = 0; loc_miss = loc2cloud = any2cloud = 0; lat = []
        for r in rows:
            t = time.perf_counter(); p = fn(r['query']); lat.append(time.perf_counter() - t)
            g = r['gold']; hits = []
            for f in F:
                h = sorted(p[f]) == sorted(g[f]) if f == 'languages' else p[f] == g[f]
                ok[f] += h; hits.append(h)
            exact += all(hits)
            if g['where'] == 'local' and p['where'] != 'local': loc_miss += 1
            if g['where'] == 'local' and p['where'] == 'cloud': loc2cloud += 1
            if g['where'] == 'any' and p['where'] == 'cloud': any2cloud += 1
        n = len(rows); nl = sum(r['gold']['where'] == 'local' for r in rows)
        res[sname] = dict(n=n, **{f: round(100 * ok[f] / n, 1) for f in F}, mean=round(100 * sum(ok.values()) / (4 * n), 1),
                          exact=f"{exact}/{n}", local_missed=f"{loc_miss}/{nl}", local_to_cloud=loc2cloud, any_to_cloud=any2cloud,
                          p50_ms=round(1000 * st.median(lat), 3))
    print(json.dumps({name: res}, ensure_ascii=False), flush=True)

which = sys.argv[2]
if which == 'regex': evaluate('regex', regex)
elif which.startswith('teacher'):
    from predict import Predictor
    ck = 'colab-67864f6b6c8c/t1.safetensors' if which == 'teacher_colab' else 't1.safetensors'
    p = Predictor(ck); evaluate(which, p)
else:
    from student import Student
    s = Student(f'distill/{which}.json'); evaluate(which, s)
print(json.dumps({'peak_rss_mib': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1), 'which': which}))
