# Validation scope

This update preserves original application source, notebook, result images and all supplied model weights. No retraining or new dataset evaluation is performed.

## Public CI (no original trained weights)

```bash
python .github/scripts/check_artifacts.py
python .github/scripts/smoke_inference.py
```

The artifact checker validates Python/notebook syntax, original train/notebook and image hashes, SVG structure, confusion matrix arithmetic, class metrics, manifest schema and documentation links. The CPU smoke test creates temporary synthetic weights and artificial images, executes the matching four-output architecture, and runs the original `predict.py` with only graphical UI and CUDA selection mocked. It tests preprocessing, finite outputs, normalized probabilities and file-picker cancellation. Temporary files are removed. No dataset, original weight, network model download, training, or clinical evaluation is required.

## Local checks with supplied weights

```bash
python .github/scripts/smoke_inference.py --local
```

This mode checks all three local files against the manifest, strictly loads compatible architectures, tests finite state tensors and three artificial inputs per network (nine total), and exercises the original multiclass prediction script with the actual local weights and mocked UI. The exact architecture configuration and semantics of the binary experiments cannot be established from state dictionaries alone. These are functional tests, not accuracy tests. Only use trusted weights; original `predict.py` uses PyTorch deserialization.

## Local verification results

In the editing environment (Linux, Python 3.13.5, PyTorch 2.10.0+cpu, Torchvision 0.25.0+cpu), all five artifact-check groups passed, three synthetic-weight forward passes passed, all three supplied checkpoints passed SHA-256 and strict loading, and nine trained-weight forward passes passed. The original prediction script completed both the image selection and cancellation paths with synthetic and actual multiclass weights (UI mocked). Torchvision reported a deprecation warning for the original `pretrained=False` argument; the application source is preserved.

## Limits

Public CPU CI has been successfully validated through GitHub Actions. All five artifact-check groups and three synthetic-weight CPU forward passes passed, including execution of the original prediction script with the graphical interface mocked. It does not validate the private trained weights. Local validation does not establish dataset accuracy, clinical performance, GUI interaction on a real desktop or GPU compatibility. To verify the GUI, run the original script with trusted local weights and a synthetic or authorized de-identified image; check the file dialog and displayed class/score. Preserve originals and record any new experiment separately. See [RESULTS.md](RESULTS.md) for metric limitations.
