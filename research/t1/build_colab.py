"""Build a self-contained Google Colab notebook from the T1 experiment."""
import base64
import hashlib
import json
import textwrap
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
cells = []


def cell(key, source, markdown=False):
    kind = 'markdown' if markdown else 'code'
    c = dict(id=key, cell_type=kind, metadata={'id': key},
             source=(textwrap.dedent(source).strip() + '\n').splitlines(keepends=True))
    if not markdown:
        c.update(execution_count=None, outputs=[])
    cells.append(c)


cell('intro', """
# Parsebench T1 · THX-01
Один прогон с базового энкодера. Обновляем последний блок и четыре классификатора.
Выберите **Среда выполнения → Выполнить все**. При наличии CUDA используется GPU,
иначе обучение идёт на CPU. Платный ускоритель не требуется.

Данные встроены в ноутбук. Скачиваются зависимости и публичная база doofz/THX-01.
Google Drive не подключается. Последняя ячейка скачивает ZIP с результатами.
Сохраните его до отключения среды. Ответ модели о месте обработки не даёт разрешения на передачу данных.
""", True)

cell('setup', """
import base64, hashlib, json, os, subprocess, sys, tempfile, zipfile, zlib
from pathlib import Path
import torch

work = Path(tempfile.mkdtemp(prefix='parsebench-t1-'))
env = os.environ.copy()
env['T1_DEVICE'] = 'cuda' if torch.cuda.is_available() else 'cpu'
env['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
env['TOKENIZERS_PARALLELISM'] = 'false'
print(work, 'torch', torch.__version__, env['T1_DEVICE'])
if env['T1_DEVICE'] == 'cuda':
    print(torch.cuda.get_device_name(0))

def run(script, log):
    with (work / log).open('w') as f, subprocess.Popen(
        [sys.executable, '-u', script], cwd=work, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True
    ) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
            f.write(line)
        if proc.wait():
            raise RuntimeError(f'{script} failed, see {log}')
""")
cell('install', """
# Keep the runtime's CUDA-enabled PyTorch. Run training in a fresh Python process.
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'transformers==5.26.0', 'tokenizers==0.23.3', 'safetensors==0.8.0'],
               check=True)
""")
cell('dataset_title', """
## Синтетические запросы
Вложение содержит только JSONL. Сверяем SHA-256 каждого набора с локальной версией.
Модель обучается на train. Для выбора весов используется dev. Результаты на test
и старом наборе считаются после выбора лучшей эпохи.
""", True)
inputs = {name: (ROOT / name).read_bytes() for name in ('train.jsonl', 'dev.jsonl', 'test.jsonl')}
legacy = [json.loads(s) for s in (ROOT.parent / 't1_queries.jsonl').read_text().splitlines() if s]
for r in legacy:
    r['gold'].pop('ram_gb', None)
    r['gold']['languages'].sort()
inputs['legacy.jsonl'] = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in legacy).encode()
payload = {k: [hashlib.sha256(v).hexdigest(), base64.b64encode(zlib.compress(v, 9)).decode()]
           for k, v in inputs.items()}
cell('dataset', 'payload = ' + json.dumps(payload, indent=2) + """
seen = set()
for name, (digest, encoded) in payload.items():
    raw = zlib.decompress(base64.b64decode(encoded))
    assert hashlib.sha256(raw).hexdigest() == digest
    rows = [json.loads(s) for s in raw.splitlines()]
    for row in rows:
        q = row['query'].casefold().strip()
        assert q and q not in seen
        seen.add(q)
    (work / name).write_bytes(raw)
    print(name, len(rows), digest[:12])
""")
cell('source_title', """
## Код обучения
Блоки ниже записывают модули Python во временную папку текущего запуска.
Параметры по умолчанию совпадают с локальным опытом, включая seed 407 и batch 32.
""", True)
for name in ('data', 'model', 'predict', 'train'):
    source = (ROOT / f'{name}.py').read_text()
    if name == 'data':
        source = source.split('def lines(')[0]
    assert "'''" not in source
    cell('src_' + name, f"(work / '{name}.py').write_text(r'''" + source + "''')")

cell('base', """
# Download only config, tokenizer and safe tensor weights, no repository code.
revision = next(line for line in (work / 'model.py').read_text().splitlines()
                if line.startswith('REV = ')).split("'")[1]
download = '''
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id="doofz/THX-01", revision=sys.argv[1], token=False,
      allow_patterns=["encoder/config.json", "tokenizer/*", "model.safetensors"]))
'''
env['THX_DIR'] = subprocess.check_output([sys.executable, '-c', download, revision],
                                         cwd=work, env=env, text=True).strip().splitlines()[-1]
print('THX-01', revision)
""")
cell('fit', """
run('train.py', 'train.log')
print('Лучшие веса', (work / 't1.safetensors').stat().st_size, 'байт')
""")
cell('score_title', """
## Сравнение с локальным прогоном
После обучения заново загружаем лучший чекпойнт и проверяем его в режиме CPU.
Столбцы local и regex берутся из сохранённых метрик на тех же данных.
Отдельно проверяем пропуски требования локальной обработки и прямые ошибки local → cloud.
""", True)
metrics = json.loads((ROOT / 'metrics.json').read_text())
baseline = {s: {k: metrics[s][k]['exact'] for k in ('regex', 'model')} for s in ('test', 'legacy')}
src = (ROOT / 'evaluate.py').read_text()
scoring = """import json, hashlib, sys, torch, transformers
from data import ROOT, FIELDS, read
from predict import Predictor, CHECKPOINT

""" + src[src.index('def hits('):src.index('def paired_interval(')] + """
predict = Predictor()
for split in ('train', 'dev'):
    assert predict.meta[split] == hashlib.sha256((ROOT / (split+'.jsonl')).read_bytes()).hexdigest()
report = dict(meta=predict.meta, torch=torch.__version__, transformers=transformers.__version__,
              sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest())
for split in ('test', 'legacy'):
    rows = read(ROOT / (split+'.jsonl'))
    with (ROOT / (split+'.predictions.jsonl')).open('w') as f:
        for row in rows:
            row['model'] = predict(row['query'])
            print(json.dumps(row, ensure_ascii=False), file=f)
    report[split] = metrics(rows, 'model')
(ROOT / 'report.json').write_text(json.dumps(report, indent=2))
"""
cell('score', "(work / 'score.py').write_text(r'''" + scoring + "''')\n" +
     'baseline = ' + repr(baseline) + """
run('score.py', 'score.log')
report = json.loads((work / 'report.json').read_text())
report.update(baseline_exact=baseline, device=env['T1_DEVICE'])
(work / 'report.json').write_text(json.dumps(report, indent=2))
print('Эпоха', report['meta']['epoch'])
for key, local in baseline.items():
    m = report[key]
    print(key, 'n', m['n'], 'Colab', m['exact'], 'local', local['model'], 'regex', local['regex'])
    print('Средняя точность по полям', m['mean_pct'], '%', m['correct'])
    print('Пропущено запретов', m['missed_local'], 'из', m['local'], 'local → cloud', m['local_to_cloud'])
""")
cell('export', """
archive = work / ('parsebench-t1-' + report['sha256'][:12] + '.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in ['t1.safetensors', 'report.json', 'train.log', 'score.log',
                 'data.py', 'model.py', 'predict.py', 'train.py', 'score.py',
                 'test.predictions.jsonl', 'legacy.predictions.jsonl', *payload]:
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
    colab=dict(name='Parsebench_T1.ipynb', provenance=[])))
for c in cells:
    if c['cell_type'] == 'code':
        compile(''.join(c['source']), c['id'], 'exec')
(ROOT / 'Parsebench_T1.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n')
