"""Build an offline KD notebook. Only compressed data is embedded as base64."""
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

HERE = Path(__file__).resolve().parent
T1 = HERE.parent
cells = []


def cell(name, source, md=False):
    c = dict(cell_type='markdown' if md else 'code', id=name, metadata={'id': name},
             source=(textwrap.dedent(source).strip()+'\n').splitlines(keepends=True))
    if not md:
        compile(''.join(c['source']), name, 'exec')
        c.update(execution_count=None, outputs=[])
    cells.append(c)


def attach(name, data):
    digest = hashlib.sha256(data).hexdigest()
    chunks = textwrap.wrap(base64.b64encode(zlib.compress(data, 9)).decode(), width=2000)
    source = f"# {name} · JSON\nunpack({name!r}, {digest!r}, (\n" + ''.join(f'    {s!r}\n' for s in chunks) + '))'
    cell('data-'+name.replace('.', '-'), source)
    cells[-1]['metadata']['cellView'] = 'form'
    cells[-1]['source'].insert(0, '# @title '+name+' · проверка SHA-256\n')


cell('description', """
# Parsebench · дистилляция THX-01 для CPU
Выполните все ячейки. Нужен только стандартный PyTorch в среде Colab.
Запуск возможен на CPU или CUDA, без доступа к Google Drive и без ключей.

Учитель — проверенная версия T4, эпоха 9. Его логиты уже вычислены на обучающих запросах.
Во время запуска заново обучаются четыре компактные модели. Основная модель называется student.
Финальная ячейка скачивает архив с их весами и журналом. Для локального запуска
понадобятся только student.py и student.json.

Наборы синтетические. Модель не даёт разрешения на передачу документов.
""", True)
cell('setup', """
import base64, hashlib, json, os, subprocess, sys, tempfile, zipfile, zlib
from pathlib import Path
work = Path(tempfile.mkdtemp(prefix='parsebench-kd-'))
env = dict(os.environ, T1_DATA=str(work), T1_OUT=str(work))
print('Рабочий каталог', work)

def unpack(name, digest, text):
    data = zlib.decompress(base64.b64decode(text, validate=True))
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(name)
    (work / name).write_bytes(data)
    print(name, len(data), 'bytes', digest[:12])
""")
for name in ['train.jsonl','dev.jsonl']:
    attach(name, (T1 / name).read_bytes())
attach('logits.json', (HERE / 'logits.json').read_bytes())
cell('method', """
## Обучение
В каждом варианте модель видит слова и фрагменты слов длины 3–5 символов. Для каждого поля
она учится выбирать важные слова. Используем минимум ошибки на dev и экспорт в INT8.

* control — только эталонные метки.
* hard_teacher — метки и дискретные ответы учителя.
* student — метки и распределения учителя при температуре 2.
* extra — к дистилляции добавлены 2 006 укороченных запросов без ручной разметки.
""", True)
for name in ['student.py', 'train_student.py']:
    source = (HERE / name).read_text()
    assert "'''" not in source
    cell(name.replace('.', '-'), f"(work / '{name}').write_text(r'''"+source+"''')")
cell('train', """
with (work / 'training.log').open('w') as log, subprocess.Popen(
    [sys.executable, '-u', 'train_student.py'], cwd=work, env=env, text=True,
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT
) as proc:
    for line in proc.stdout:
        print(line, end='', flush=True)
        log.write(line)
    if proc.wait():
        raise RuntimeError('Training failed')
training = json.loads((work / 'training.json').read_text())
print('Устройство', training['device'], 'версия PyTorch', training['torch'])
print('Учитель', training['teacher_sha256'])
""")
cell('eval-heading', """
## Контроль после обучения
Для учителя и regex используются сохранённые ответы с Mac. Для каждого ученика
запускается отдельный процесс CPU. Время и RSS относятся только к текущей среде.
Время учителя на другой машине здесь не сравнивается.
""", True)
for split in ['test','legacy']:
    data = [json.loads(l) for l in (T1 / 'colab-67864f6b6c8c' / (split+'.predictions.jsonl')).read_text().splitlines()]
    attach(split+'.json', json.dumps([{k:r[k] for k in ('id','query','gold','model','regex')}
         for r in data], ensure_ascii=False, separators=(',', ':')).encode())
score = """
import hashlib, json, resource, statistics, sys, time
from pathlib import Path
from student import Student
train = json.loads(Path('training.json').read_text())
cases = {s: json.loads(Path(s+'.json').read_text()) for s in ['test','legacy']}
report = {}
for name in ['teacher','regex',sys.argv[1]]:
    if name not in ('teacher','regex'):
        path = Path(name+'.json')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==train[name]['sha256']
        predict = Student(path)
        for r in cases['test'][:5]:
            predict(r['query'])
    times = []
    report[name] = {}
    for split, rows in cases.items():
        predictions = []
        for r in rows:
            if name in ('regex','teacher'):
                pred = r['regex' if name=='regex' else 'model']
            else:
                start = time.perf_counter_ns()
                pred = predict(r['query'])
                times.append((time.perf_counter_ns()-start)/1e6)
            predictions.append(pred)
        pairs = list(zip(rows, predictions))
        exact = sum(r['gold']==p for r,p in pairs)
        fields = sum(sum(p[k]==v for k,v in r['gold'].items()) for r,p in pairs)
        missed = sum(r['gold']['where']=='local' and p['where']!='local' for r,p in pairs)
        report[name][split] = dict(n=len(rows),exact=exact,mean_pct=round(fields*25/len(rows),2),missed_local=missed)
    if times:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report[name].update(p50_ms=statistics.median(times), p95_ms=sorted(times)[int(.95*len(times))],
                            peak_mib=peak/(1024**2 if sys.platform=='darwin' else 1024))
print(json.dumps(report))
"""
cell('score-code', "(work / 'score.py').write_text(r'''"+score+"''')")
cell('score', """
report = {}
for name in ('control','hard_teacher','student','extra'):
    report.update(json.loads(subprocess.check_output(
        [sys.executable, 'score.py', name], cwd=work, env=env, text=True)))
for name, r in report.items():
    print(name, r)
(work / 'results.json').write_text(json.dumps(report, indent=2))
""")
cell('pack', """
archive = work / ('parsebench-kd-' + training['student']['sha256'][:12] + '.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in ['student.py', 'student.json', 'control.json', 'hard_teacher.json', 'extra.json',
                 'results.json', 'training.log', 'training.json']:
        z.write(work / name, name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print(archive, archive.stat().st_size, 'bytes')
""")
cell('download', """
from google.colab import files
files.download(str(archive))
""")

notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(
    kernelspec=dict(name='python3', display_name='Python 3', language='python'),
    colab=dict(name='Parsebench_Distill.ipynb', provenance=[])))
(HERE / 'Parsebench_Distill.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n')
