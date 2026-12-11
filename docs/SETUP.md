# Setup

The public repository does not distribute weights or datasets. Work from its root and use a clean environment. Python 3.11 is the public CI target; local verification was performed on Linux/Python 3.13.5 using PyTorch 2.10.0+cpu and Torchvision 0.25.0+cpu. The original local dependency snapshot specified torch 2.11.0 and torchvision 0.26.0 but is not proof of the training environment. The existing public `requirements.txt` remains unchanged; the new scoped requirements files provide the validation path.

## Windows CPU

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements/ci.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe .github/scripts/check_artifacts.py
.\.venv\Scripts\python.exe .github/scripts/smoke_inference.py
```

On Linux/macOS use `python3 -m venv .venv` and `.venv/bin/python` instead of Windows paths. On macOS install the matching torch/torchvision releases from the default package index rather than the Linux/Windows CPU index. GUI operation requires a functioning desktop and Tkinter (on some Linux distributions install the system Python Tk package). The headless smoke test mocks the GUI and does not need a desktop.

## Local trained weights

Create `models/` and place the trusted main file `brain_tumor_multiclass.pth` there. The [manifest](../results/recorded/model_manifest.json) contains its SHA-256. Do not obtain an untrusted pickle-based checkpoint or commit weights. For the original GUI run `python predict.py` in the activated environment. To verify all three originally supplied archives, keep them in `models/` and run `python .github/scripts/smoke_inference.py --local`. No original files are modified by this test. Use synthetic or authorized de-identified research inputs only.

## GPU

The original scripts automatically choose CUDA if PyTorch reports it available, otherwise CPU. Install a matched torch/torchvision CUDA wheel pair using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Check driver compatibility, including Blackwell support on an RTX 50-series GPU, before using CUDA. This update did not verify any GPU configuration. Use a CPU-only wheel if GPU drivers are unreliable; this avoids automatic CUDA selection.

## Optional training and plotting

Install `requirements/training.txt` on top of the matched PyTorch pair. The separate training dependencies include scikit-learn and seaborn, which are imported by the original script. Use a scratch copy of the project: `train.py` initializes ImageNet weights (may download them), trains for ten epochs and overwrites the multiclass model and original plots. Do not retrain just to run inference.

The original README identifies the Kaggle Brain Tumor MRI Dataset. Obtain the intended dataset with appropriate rights. Arrange class subdirectories in `data/raw/Training/` and `data/raw/Testing/` with identical class names (`glioma`, `meningioma`, `notumor`, `pituitary`). Verify their counts, duplicate handling and patient-level split independently. The exact original dataset is not supplied in the backup or repository. The Testing directory is used during training as validation. No independent test performance is established.

Run `python train.py` only if intentionally starting a new experiment. Preserve the original files separately. The notebook uses relative paths from the project root; set its working directory accordingly. No trained weight, raw dataset, environment or credential should be staged for Git.
