# MiniGPT — free Google Colab training

This notebook trains a **small model from random initialization** on a free Colab GPU. It does not train the 2.4B model. Use only text you created or are licensed/authorized to use.

## 1. Select a free GPU
In Colab: Runtime → Change runtime type → T4 GPU (if offered).

## 2. Clone MiniGPT and install dependencies
```python
!git clone https://github.com/ICode-Kid/MiniGPT.git
%cd MiniGPT
!pip -q install -r model/requirements.txt
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU runtime, then rerun.")
```

## 3. Add your training text
Upload one or more UTF-8 .txt files that you wrote or have permission to use. Keep them in `model/data/`.
```python
from google.colab import files
from pathlib import Path
uploaded = files.upload()
data_dir = Path("model/data")
data_dir.mkdir(parents=True, exist_ok=True)
for name, content in uploaded.items():
    if not name.lower().endswith(".txt"):
        print("Skipped non-TXT file:", name)
        continue
    (data_dir / Path(name).name).write_bytes(content)
print("Text files:", len(list(data_dir.rglob("*.txt"))))
```

## 4. Train tokenizer and prepare tokens
```python
!python model/train_tokenizer.py --data model/data --out model/tokenizer --vocab-size 8000
!python model/prepare_data.py --data model/data --tokenizer model/tokenizer/minigpt.model --out model/processed --validation-fraction 0.05
```

If the corpus is too small for the requested vocabulary or context length, add more authorized text. The scripts deliberately do not download data automatically.

## 5. Match model vocabulary to the trained tokenizer
```python
import json
import sentencepiece as spm
from pathlib import Path
cfg = json.loads(Path("model/configs/colab-free.json").read_text())
cfg["vocab_size"] = spm.SentencePieceProcessor(model_file="model/tokenizer/minigpt.model").get_piece_size()
Path("model/configs/colab-free-local.json").write_text(json.dumps(cfg, indent=2))
print("Tokenizer vocabulary:", cfg["vocab_size"])
```

## 6. Start actual small-model pretraining
Start with a short session. Colab can disconnect or reclaim free GPUs, so checkpoints are saved to the runtime disk. Download them before ending the session.
```python
!python model/pretrain_colab.py --config model/configs/colab-free-local.json --steps 100 --batch-size 1 --grad-accum 8 --save-every 25 --log-every 5
```

## 7. Download the checkpoint
```python
from google.colab import files
files.download("model/checkpoints-colab/latest.pt")
```

For a later session, restore the checkpoint file to `model/checkpoints-colab/latest.pt` and run with `--resume`. Free GPU availability and session length are not guaranteed.
