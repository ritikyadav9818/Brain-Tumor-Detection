"""CPU smoke test. Default mode uses synthetic weights; --local uses trusted local archives.
No dataset, training, model downloads or modifications to original files.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']


def resnet(outputs):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(.5), nn.Linear(512, 512), nn.ReLU(),
                             nn.Dropout(.3), nn.Linear(512, outputs))
    return model.eval()


def check_forward(model, outputs):
    model.eval()
    for t in model.state_dict().values():
        assert torch.isfinite(t).all(), 'Non-finite state tensor'
    # Deterministic artificial images, not patient scans.
    preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    images = [Image.new('RGB', (96, 128), (40, 90, 180)), Image.new('L', (71, 101), 128), Image.fromarray(np.random.default_rng(42).integers(0, 256, (90, 130, 3), dtype=np.uint8))]
    x = torch.stack([preprocess(im.convert('RGB')) for im in images])
    assert x.shape == (3, 3, 224, 224)
    with torch.inference_mode():
        y = model(x)
        probs = y.softmax(1)
    assert y.shape == (3, outputs) and torch.isfinite(y).all()
    assert (probs >= 0).all() and (probs <= 1).all()
    assert torch.allclose(probs.sum(1), torch.ones(3), atol=1e-6)
    return 3


def check_original_predict(weights):
    # Preserve the source: mock only the UI and CUDA selection, run in a scratch directory.
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / 'models').mkdir()
        torch.save(weights, d / 'models/brain_tumor_multiclass.pth')
        sample = d / 'synthetic.png'
        Image.new('L', (71, 101), 128).save(sample)
        tk = ModuleType('tkinter')
        dialog = ModuleType('tkinter.filedialog')
        class Root:
            def withdraw(self): pass
        tk.Tk = Root
        tk.filedialog = dialog
        previous = Path.cwd()
        try:
            os.chdir(d)
            with patch.dict(sys.modules, {'tkinter': tk, 'tkinter.filedialog': dialog}), patch('torch.cuda.is_available', return_value=False), patch.object(plt, 'show'):
                dialog.askopenfilename = lambda **kwargs: str(sample)
                ns = runpy.run_path(str(ROOT / 'predict.py'), run_name='__main__')
                assert ns['class_names'] == CLASSES
                assert ns['input_tensor'].shape == (1, 3, 224, 224)
                assert ns['pred_class'] in CLASSES
                assert torch.isfinite(ns['probs']).all()
                assert abs(float(ns['probs'].sum()) - 1) < 1e-6
                assert 0 <= ns['conf'] <= 100
                dialog.askopenfilename = lambda **kwargs: ''
                try:
                    runpy.run_path(str(ROOT / 'predict.py'), run_name='__main__')
                except SystemExit as e:
                    assert e.code in (None, 0)
                else:
                    raise AssertionError('Expected cancellation to exit')
        finally:
            os.chdir(previous)
            plt.close('all')
    print('PASS: original predict.py image path and cancellation (UI mocked)')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--local', action='store_true', help='Check all three trusted supplied archives, by hash')
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if not args.local:
        m = resnet(4)
        count = check_forward(m, 4)
        print(f'PASS: {count} synthetic-weight CPU forward passes; NOT trained-model validation')
        check_original_predict(m.state_dict())
        return
    manifest = json.loads((ROOT/'results/recorded/model_manifest.json').read_text())
    count = 0
    for record in manifest['models']:
        file = ROOT/'models'/record['file']
        assert file.stat().st_size == record['bytes']
        assert hashlib.sha256(file.read_bytes()).hexdigest() == record['sha256']
        state = torch.load(file, map_location='cpu', weights_only=True)
        if record['file'] == 'best_model.pth':
            m = models.efficientnet_b0(weights=None)
            m.classifier[1] = nn.Linear(1280, 2)
        else:
            m = resnet(record['outputs'])
        m.load_state_dict(state, strict=True)
        count += check_forward(m, record['outputs'])
        print(f'PASS: {file.name} hash, strict loading, finite tensors and 3 CPU forwards')
        if record['outputs'] == 4:
            check_original_predict(state)
    print(f'PASS: {count} trained-weight CPU forward passes on synthetic inputs; not accuracy evaluation')

if __name__ == '__main__':
    main()
