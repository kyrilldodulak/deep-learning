"""Спільне ядро ЛР3: поділ, дані, перетворення, модель, режими, цикл навчання."""

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import ResNet18_Weights, resnet18

LAB_DIR = Path(__file__).parent
SPLIT_CSV = LAB_DIR / "split.csv"
RUNS_DIR = LAB_DIR / "runs"

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
IMG_SIZE = 160
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
N_TRAIN_PER_CLASS = 200

EPOCHS = 8
TRAIN_BATCH = 32
EVAL_BATCH = 64
WEIGHT_DECAY = 1e-4

REGIMES = ("scratch", "frozen", "unfreeze")
RUNS = [("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3), ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3)]
TOP_MODULES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]
# Що навчається (requires_grad=True) і групи оптимізатора: (модуль, швидкість навчання).
TRAINABLE = {
    "scratch": None,  # уся мережа
    "frozen": ["fc"],
    "unfreeze": ["layer4", "fc"],
}
OPT_GROUPS = {
    "scratch": [("all", 3e-3)],
    "frozen": [("fc", 3e-3)],
    "unfreeze": [("fc", 3e-3), ("layer4", 3e-4)],
}
# Модулі, що переводяться в eval() під час навчання (заморожений кістяк).
EVAL_MODULES = {
    "scratch": [],
    "frozen": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    "unfreeze": ["conv1", "bn1", "layer1", "layer2", "layer3"],
}


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------- поділ

def class_dir(root: Path, part: str, label: str) -> Path:
    sub = "seg_train" if part == "train" else "seg_test"
    return root / sub / sub / label


def make_split(root: Path) -> list[dict]:
    """Поділ за процедурою з умови. Файли кожного класу відсортовані як рядки."""
    rows = []
    rng = np.random.default_rng(0)  # один генератор для всіх класів train
    for label in CLASSES:
        files = sorted(p.name for p in class_dir(root, "train", label).iterdir() if p.suffix == ".jpg")
        idx = np.arange(len(files))
        rng.shuffle(idx)
        rows += [{"file": files[i], "label": label, "part": "train"} for i in idx[:N_TRAIN_PER_CLASS]]
    rng = np.random.default_rng(0)  # новий генератор для validation/test
    for label in CLASSES:
        files = sorted(p.name for p in class_dir(root, "test", label).iterdir() if p.suffix == ".jpg")
        idx = np.arange(len(files))
        rng.shuffle(idx)
        cut = len(files) // 2
        rows += [{"file": files[i], "label": label, "part": "validation"} for i in idx[:cut]]
        rows += [{"file": files[i], "label": label, "part": "test"} for i in idx[cut:]]
    return rows


def write_split(rows: list[dict], path: Path = SPLIT_CSV) -> None:
    lines = ["file,label,part"] + [f"{r['file']},{r['label']},{r['part']}" for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_split(path: Path = SPLIT_CSV) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()[1:]
    return [dict(zip(("file", "label", "part"), line.split(","))) for line in lines]


def split_sha256(path: Path = SPLIT_CSV) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_control(rows: list[dict]) -> dict[tuple[str, str], tuple[int, int]]:
    """(клас, частина) -> (кількість, сума числових імен файлів)."""
    out = {}
    for label in CLASSES:
        for part in ("train", "validation", "test"):
            nums = [int(r["file"].removesuffix(".jpg")) for r in rows if r["label"] == label and r["part"] == part]
            out[(label, part)] = (len(nums), sum(nums))
    return out


# Контрольна таблиця з умови: (кількість, сума).
EXPECTED_CONTROL = {
    ("buildings", "train"): (200, 1996761), ("buildings", "validation"): (218, 4837323), ("buildings", "test"): (219, 4837559),
    ("forest", "train"): (200, 2032625), ("forest", "validation"): (237, 5276962), ("forest", "test"): (237, 5291326),
    ("glacier", "train"): (200, 2183923), ("glacier", "validation"): (276, 6135652), ("glacier", "test"): (277, 6157250),
    ("mountain", "train"): (200, 1950345), ("mountain", "validation"): (262, 5789535), ("mountain", "test"): (263, 5849765),
    ("sea", "train"): (200, 1987613), ("sea", "validation"): (255, 5655068), ("sea", "test"): (255, 5668011),
    ("street", "train"): (200, 1841817), ("street", "validation"): (250, 5541845), ("street", "test"): (251, 5547533),
}


# ---------------------------------------------------------------- дані

TRAIN_TF = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
EVAL_TF = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


class SplitDataset(Dataset):
    """Зображення однієї частини в порядку рядків split.csv."""

    def __init__(self, root: Path, part: str, transform):
        self.items = [
            (class_dir(root, part, r["label"]) / r["file"], CLASSES.index(r["label"]))
            for r in read_split() if r["part"] == part
        ]
        self.files = [p.name for p, _ in self.items]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as img:
            x = self.transform(img.convert("RGB"))
        return x, label


def train_loader(root: Path) -> DataLoader:
    # Без власного generator: перемішування бере глобальний генератор PyTorch.
    return DataLoader(SplitDataset(root, "train", TRAIN_TF), batch_size=TRAIN_BATCH,
                      shuffle=True, drop_last=False, num_workers=0)


def eval_loader(root: Path, part: str) -> DataLoader:
    return DataLoader(SplitDataset(root, part, EVAL_TF), batch_size=EVAL_BATCH, shuffle=False, num_workers=0)


# ---------------------------------------------------------------- модель

def build(regime: str, seed: int, dev: torch.device):
    """Кроки 1–5 з умови. Повертає (model, optimizer)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    weights = None if regime == "scratch" else ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    trainable = TRAINABLE[regime]
    for name, p in model.named_parameters():
        p.requires_grad = trainable is None or name.split(".")[0] in trainable
    model.to(dev)
    groups = []
    for module, lr in OPT_GROUPS[regime]:
        params = list(model.parameters()) if module == "all" else list(getattr(model, module).parameters())
        groups.append({"params": params, "lr": lr, "name": module})
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    return model, opt


def set_train_mode(model: torch.nn.Module, regime: str) -> None:
    """model.train(), потім eval() для заморожених модулів — щоб не оновлювались ковзні статистики BN."""
    model.train()
    for name in EVAL_MODULES[regime]:
        getattr(model, name).eval()


@torch.no_grad()
def predict_logits(model: torch.nn.Module, loader: DataLoader, dev: torch.device) -> np.ndarray:
    model.eval()
    return torch.cat([model(x.to(dev)).float().cpu() for x, _ in loader]).numpy()


def macro_f1(labels: np.ndarray, logits: np.ndarray) -> float:
    return float(f1_score(labels, logits.argmax(axis=1), average="macro", labels=list(range(len(CLASSES)))))


def loader_labels(loader: DataLoader) -> np.ndarray:
    return np.array([label for _, label in loader.dataset.items])


# ---------------------------------------------------------------- журнал запуску

def git_info() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=LAB_DIR, capture_output=True, text=True).stdout.strip()
    commit = run("rev-parse", "HEAD")
    dirty = bool(run("status", "--porcelain", "--untracked-files=no", "--", "."))
    return {"commit": commit or None, "uncommitted_changes": dirty}


def settings(regime: str, seed: int, opt: torch.optim.Optimizer, dev: torch.device) -> dict:
    defaults = {k: v for k, v in opt.defaults.items() if k in ("betas", "eps", "amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused")}
    return {
        "regime": regime,
        "seed": seed,
        "transforms": {
            "train": [f"RandomResizedCrop({IMG_SIZE}, scale=(0.7, 1.0), ratio=(0.75, 1.3333), interpolation=bilinear, antialias=True)",
                      "RandomHorizontalFlip(p=0.5)", "ToTensor()", f"Normalize(mean={MEAN}, std={STD})"],
            "eval": [f"Resize(({IMG_SIZE}, {IMG_SIZE}), interpolation=bilinear, antialias=True)", "ToTensor()",
                     f"Normalize(mean={MEAN}, std={STD})"],
        },
        "model": {
            "arch": "resnet18",
            "weights": None if regime == "scratch" else "ResNet18_Weights.IMAGENET1K_V1",
            "fc": "Linear(512, 6), стандартна ініціалізація",
            "trainable": TRAINABLE[regime] or "all",
            "eval_modules_during_training": EVAL_MODULES[regime],
            "bn_momentum": 0.1,
            "bn_eps": 1e-5,
        },
        "optimizer": {
            "type": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "groups": [{"name": g["name"], "lr": g["lr"], "n_params": sum(p.numel() for p in g["params"])} for g in opt.param_groups],
            **{k: (list(v) if isinstance(v, tuple) else v) for k, v in defaults.items()},
        },
        "loss": "CrossEntropyLoss(reduction='mean')",
        "training": {
            "epochs": EPOCHS,
            "train_batch_size": TRAIN_BATCH,
            "shuffle": True,
            "drop_last": False,
            "num_workers": 0,
            "eval_batch_size": EVAL_BATCH,
            "steps_per_epoch": -(-1200 // TRAIN_BATCH),
            "total_steps": EPOCHS * -(-1200 // TRAIN_BATCH),
            "lr_schedule": None,
            "grad_clipping": None,
            "mixed_precision": False,
            "label_smoothing": 0.0,
            "class_weights": None,
            "early_stopping": None,
            "dtype": "float32",
        },
        "device": str(dev),
    }


def train_run(root: Path, regime: str, seed: int, dev: torch.device, out_dir: Path) -> dict:
    """Один навчальний запуск протоколу: 8 епох, після кожної — macro-F1 на validation."""
    model, opt = build(regime, seed, dev)
    loss_fn = torch.nn.CrossEntropyLoss()
    tr = train_loader(root)
    va = eval_loader(root, "validation")
    y_va = loader_labels(va)
    log = {"train_loss": [], "val_macro_f1": []}
    t0 = time.perf_counter()
    for epoch in range(EPOCHS):
        set_train_mode(model, regime)
        total = 0.0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        logits = predict_logits(model, va, dev)
        log["train_loss"].append(total / len(tr.dataset))
        log["val_macro_f1"].append(macro_f1(y_va, logits))
        print(f"  [{regime} seed {seed}] епоха {epoch + 1}/{EPOCHS}: loss={log['train_loss'][-1]:.4f}, "
              f"val macro-F1={log['val_macro_f1'][-1]:.4f}", flush=True)
    train_time = time.perf_counter() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "val_logits.npy", logits)
    torch.save(model.state_dict(), out_dir / "weights.pt")  # локально, до репозиторію не йде
    record = {
        **settings(regime, seed, opt, dev),
        **git_info(),
        "split_sha256": split_sha256(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "numpy": np.__version__},
        "device_name": device_name(dev),
        "train_loss_per_epoch": log["train_loss"],
        "val_macro_f1_per_epoch": log["val_macro_f1"],
        "final_val_macro_f1": log["val_macro_f1"][-1],
        "train_time_sec": train_time,
    }
    (out_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def device_name(dev: torch.device) -> str:
    if dev.type == "cuda":
        return torch.cuda.get_device_name(dev)
    if dev.type == "mps":
        return f"Apple MPS ({platform.machine()}, {platform.processor() or 'arm'})"
    return f"CPU ({platform.processor() or platform.machine()})"


# ---------------------------------------------------------------- вибір конфігурації

def load_run_records(runs_dir: Path = RUNS_DIR) -> dict[tuple[str, int], dict]:
    return {(r, s): json.loads((runs_dir / f"{r}_seed{s}" / "run.json").read_text(encoding="utf-8")) for r, s in RUNS}


def select_run(records: dict[tuple[str, int], dict]) -> tuple[str, int, dict[str, float]]:
    """Режим із найбільшим середнім F за зернами, у ньому — запуск із найбільшим F (лише validation)."""
    means = {}
    for regime in REGIMES:
        vals = [rec["final_val_macro_f1"] for (r, _), rec in records.items() if r == regime]
        means[regime] = float(np.mean(vals))
    best_regime = max(REGIMES, key=lambda r: means[r])
    seeds = [(s, rec["final_val_macro_f1"]) for (r, s), rec in records.items() if r == best_regime]
    best_seed = max(seeds, key=lambda t: t[1])[0]
    return best_regime, best_seed, means
