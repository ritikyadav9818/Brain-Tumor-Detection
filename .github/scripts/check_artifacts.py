"""Read-only checks for the repository and the transcribed recorded evaluation."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
# Exact original Git blob hashes. The local full archive preserves the uploaded
# predict.py's comment/line-ending variant; both versions have identical logic.
IMAGES = {
 'accuracy.png':'c08d1cf4f58b2e3b693492c93d7bb9cf47a2aedd',
 'confusion_matrix.png':'8e497d78c5b28f6528fa3452f955ac1e0a3b7342',
 'gradcam.png':'e924851bcc8dbe2ca57775a9043491a9d0c27fbc',
 'loss.png':'96b071a880becf22439e9e1033f5c39c2e8e9890',
 'plot_acc_class.png':'960c7186262289ef02d119635919c3cd770aea63',
 'plot_loss_class.png':'81dfd36f44aa9502e15987144f3bd0ded5cf2f45',
 'roc_curve.png':'20c072c757d0d0e0c93dfd0540bce37c9837d607',
 'sample_predictions.png':'c90aa6b07dd3080a5af5120ac9b186ca30f9caba',
}

def git_blob(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()

for name in ['train.py','predict.py']:
    ast.parse((ROOT/name).read_text(encoding='utf-8-sig'))
assert git_blob((ROOT/'train.py').read_bytes().replace(b'\r\n', b'\n')) == '15f5752d2d2589eff27d0a99aae14fa800c5f069'
nb = ROOT/'notebooks/brain_tumor_training.ipynb'
assert git_blob(nb.read_bytes()) == '08de17d519ba9f0f8d412b88812a574478f58159'
for cell in json.loads(nb.read_text())['cells']:
    if cell['cell_type']=='code': ast.parse(''.join(cell['source']))
print('PASS: application and notebook syntax; train and notebook original hashes')
for name, h in IMAGES.items():
    f = ROOT/'results'/name
    assert git_blob(f.read_bytes()) == h, name
    with Image.open(f) as im: im.verify()
for f in (ROOT/'docs/assets').glob('*.svg'):
    assert ET.parse(f).getroot().tag.endswith('}svg')
print('PASS: eight original PNG hashes and SVG XML')
with (ROOT/'results/recorded/confusion_matrix.csv').open(newline='') as f:
    rows = list(csv.reader(f))
assert rows[0][1:] == CLASSES and [r[0] for r in rows[1:]] == CLASSES
m = [[int(x) for x in r[1:]] for r in rows[1:]]
assert m == [[327,26,39,8],[2,386,2,10],[0,0,400,0],[0,0,0,400]]
assert sum(map(sum,m)) == 1600 and sum(m[i][i] for i in range(4)) == 1513
assert sum(m[i][2] for i in [0,1,3]) == 41
with (ROOT/'results/recorded/class_metrics.csv').open(newline='') as f:
    metrics = list(csv.DictReader(f))
for i,r in enumerate(metrics):
    tp=m[i][i]; support=sum(m[i]); pred=sum(row[i] for row in m)
    pr=tp/pred; recall=tp/support
    assert r['class']==CLASSES[i] and int(r['support'])==support and int(r['true_positive'])==tp and int(r['predicted_count'])==pred
    for key, value in [('precision',pr),('recall',recall),('f1',2*pr*recall/(pr+recall))]:
        assert math.isclose(float(r[key]),value,abs_tol=1e-9)
assert len(metrics)==4
print('PASS: matrix counts and per-class derived metrics (94.5625% overall)')
manifest=json.loads((ROOT/'results/recorded/model_manifest.json').read_text())['models']
assert len(manifest)==3 and sorted(r['outputs'] for r in manifest)==[2,2,4]
assert all(re.fullmatch('[0-9a-f]{64}',r['sha256']) and r['bytes']>0 for r in manifest)
print('PASS: local-only model manifest schema (no remote weights assumed)')
count=0
for f in [ROOT/'README.md', *(ROOT/'docs').glob('*.md')]:
    for match in re.finditer(r'\]\(([^)\s]+)\)|(?:src|href)="([^"]+)"',f.read_text()):
        link=match.group(1) or match.group(2)
        if link.startswith(('https://','http://','#')): continue
        assert (f.parent/link.split('#')[0]).exists(), (f,link)
        count+=1
print(f'PASS: {count} relative documentation references')
print('5 artifact-check groups passed')
