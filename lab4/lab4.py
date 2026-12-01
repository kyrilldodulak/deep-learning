"""ЛР4. FP32 проти INT8: експорт у ONNX, статична квантизація, якість і затримка на CPU."""

import argparse
import json
import platform
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import sklearn
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms as T

LAB_DIR = Path(__file__).parent
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

EVAL_BATCH = 64
N_CALIB = 200
ROUNDS, WARMUP, N_MEAS = 3, 20, 100

# Контрольні числа з умови: (кількість, сума числових імен файлів).
EXPECTED_SPLIT = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
EXPECTED_CALIB = (200, 1_921_470, {"buildings": 40, "forest": 35, "glacier": 36, "mountain": 33, "sea": 29, "street": 27})


# ---------------------------------------------------------------- дані

def read_split(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()[1:]
    return [dict(zip(("file", "label", "part"), line.split(","))) for line in lines]


def name_sum(rows: list[dict]) -> int:
    return sum(int(r["file"].removesuffix(".jpg")) for r in rows)


def check_split(rows: list[dict]) -> dict:
    out = {}
    for part, expected in EXPECTED_SPLIT.items():
        part_rows = [r for r in rows if r["part"] == part]
        got = (len(part_rows), name_sum(part_rows))
        assert got == expected, f"поділ {part}: {got} != {expected}"
        out[part] = {"count": got[0], "name_sum": got[1]}
    return out


def calibration_rows(rows: list[dict]) -> list[dict]:
    """200 рядків train: сортування за іменем як рядок, потім permutation(1200)[:200] з зерном 0."""
    train = sorted((r for r in rows if r["part"] == "train"), key=lambda r: r["file"])
    idx = np.random.default_rng(0).permutation(len(train))[:N_CALIB]
    calib = [train[i] for i in idx]
    counts = Counter(r["label"] for r in calib)
    got = (len(calib), name_sum(calib), {c: counts[c] for c in CLASSES})
    assert got == EXPECTED_CALIB, f"калібрувальна вибірка: {got} != {EXPECTED_CALIB}"
    return calib


def image_path(root: Path, row: dict) -> Path:
    sub = "seg_train" if row["part"] == "train" else "seg_test"
    return root / sub / sub / row["label"] / row["file"]


def load_images(root: Path, rows: list[dict], img_size: int) -> np.ndarray:
    """Перетворення як для test у ЛР3. Порядок як у rows."""
    tf = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    xs = []
    for r in rows:
        with Image.open(image_path(root, r)) as img:
            xs.append(tf(img.convert("RGB")).numpy())
    return np.stack(xs).astype(np.float32)


# ---------------------------------------------------------------- модель і ONNX

def load_model(path: Path) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ckpt["classes"]) == CLASSES, ckpt["classes"]
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def export_onnx(model: torch.nn.Module, img_size: int, path: Path) -> float:
    dummy = torch.zeros(1, 3, img_size, img_size)
    t0 = time.perf_counter()
    torch.onnx.export(model, dummy, str(path), dynamo=False, opset_version=17,
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    return time.perf_counter() - t0


def op_counts(path: Path) -> dict:
    counts = Counter(n.op_type for n in onnx.load(str(path)).graph.node)
    return {"Conv": counts["Conv"], "BatchNormalization": counts["BatchNormalization"]}


class CalibReader(CalibrationDataReader):
    """Подає калібрувальні зображення по одному, форма 1 x 3 x H x W."""

    def __init__(self, x: np.ndarray):
        self.it = iter(x)

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"input": x[None]}


def quantize(prep: Path, out: Path, calib_x: np.ndarray, per_channel: bool) -> float:
    t0 = time.perf_counter()
    quantize_static(str(prep), str(out), CalibReader(calib_x),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=per_channel,
                    calibrate_method=CalibrationMethod.MinMax)
    return time.perf_counter() - t0


def session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def runtime_ops(path: Path) -> dict:
    """Вузли графа після оптимізацій ONNX Runtime: показує, чи виконуються згортки цілочисельними ядрами."""
    with tempfile.TemporaryDirectory() as d:
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.optimized_model_filepath = str(Path(d) / "opt.onnx")
        ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        return dict(Counter(n.op_type for n in onnx.load(so.optimized_model_filepath).graph.node))


def onnx_logits(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return np.concatenate([sess.run(["logits"], {"input": x[i:i + EVAL_BATCH]})[0]
                           for i in range(0, len(x), EVAL_BATCH)])


@torch.no_grad()
def torch_logits(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    return np.concatenate([model(torch.from_numpy(x[i:i + EVAL_BATCH])).numpy()
                           for i in range(0, len(x), EVAL_BATCH)])


# ---------------------------------------------------------------- якість

def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro", labels=list(range(len(CLASSES)))))


def quality_row(y: np.ndarray, pred: np.ndarray, pred_fp32: np.ndarray) -> dict:
    """Рядок таблиці п.3 і парне порівняння з FP32 (b: варіант правий, FP32 ні; c: навпаки)."""
    n = len(y)
    ok, ok32 = pred == y, pred_fp32 == y
    b, c = int(np.sum(ok & ~ok32)), int(np.sum(~ok & ok32))
    return {
        "macro_f1": macro_f1(y, pred),
        "accuracy": float(ok.mean()),
        "agreement_with_fp32": float((pred == pred_fp32).mean()),
        "b": b,
        "c": c,
        "delta_acc": (b - c) / n,
        "se_delta_acc": float(np.sqrt(b + c) / n),
        "differs_from_noise": bool(abs(b - c) > 2 * np.sqrt(b + c)),
    }


# ---------------------------------------------------------------- діапазони каналів

def conv_ranges(path: Path) -> list[dict]:
    """Для кожного Conv: alpha_c = max|w| по вихідному каналу, r = max alpha / median alpha."""
    model = onnx.load(str(path))
    inits = {i.name: i for i in model.graph.initializer}
    out = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        w = numpy_helper.to_array(inits[node.input[1]])
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
        r = float(alpha.max() / np.median(alpha))
        out.append({"node": node.name, "shape": list(w.shape), "r": r, "bits": float(np.log2(r))})
    return out


def ranges_summary(ranges: list[dict]) -> dict:
    med = float(np.median([x["r"] for x in ranges]))
    return {"n_conv": len(ranges), "top3": sorted(ranges, key=lambda x: -x["r"])[:3],
            "median_r": med, "median_bits": float(np.log2(med))}


# ---------------------------------------------------------------- затримка

def measure(sess: ort.InferenceSession, feed: dict) -> list[float]:
    for _ in range(WARMUP):
        sess.run(None, feed)
    times = []
    for _ in range(N_MEAS):
        t0 = time.perf_counter()
        sess.run(None, feed)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)
    return times


def latency(sessions: dict[str, ort.InferenceSession], x1: np.ndarray) -> dict:
    """3 раунди, у кожному спершу FP32, потім INT8; 20 прогрівів і 100 вимірів на варіант."""
    feed = {"input": x1}
    raw = {k: [] for k in sessions}
    for _ in range(ROUNDS):
        for name, sess in sessions.items():
            raw[name].append(measure(sess, feed))
    out = {}
    for name, rounds in raw.items():
        all_ms = np.concatenate(rounds)
        out[name] = {"p50_ms": float(np.percentile(all_ms, 50)),
                     "p95_ms": float(np.percentile(all_ms, 95)),
                     "p50_by_round_ms": [float(np.percentile(r, 50)) for r in rounds],
                     "times_ms": rounds}
    lo32, hi32 = min(out["fp32"]["p50_by_round_ms"]), max(out["fp32"]["p50_by_round_ms"])
    lo8, hi8 = min(out["int8"]["p50_by_round_ms"]), max(out["int8"]["p50_by_round_ms"])
    out["speedup_p50"] = out["fp32"]["p50_ms"] / out["int8"]["p50_ms"]
    out["speedup_p95"] = out["fp32"]["p95_ms"] / out["int8"]["p95_ms"]
    out["change_measured"] = bool(hi8 < lo32 or hi32 < lo8)  # відрізки [min, max] не перетинаються
    return out


# ---------------------------------------------------------------- середовище

def environment() -> dict:
    def sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or None
        except OSError:
            return None
    flags = sh("sysctl", "hw.optional.arm.FEAT_DotProd", "hw.optional.arm.FEAT_I8MM", "hw.optional.arm.SME_I8I32")
    return {
        "cpu": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor() or platform.machine(),
        "cpu_int8_features": dict(line.split(": ") for line in flags.splitlines()) if flags else None,
        "os": f"macOS {platform.mac_ver()[0]}" if platform.system() == "Darwin" else platform.platform(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "provider": "CPUExecutionProvider",
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "latency_batch_size": 1,
    }


# ---------------------------------------------------------------- головна

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="lab3_model.pt")
    ap.add_argument("--split", type=Path, required=True, help="split.csv з ЛР3")
    ap.add_argument("--data", type=Path, required=True, help="тека з seg_train/ і seg_test/")
    ap.add_argument("--out", type=Path, default=LAB_DIR, help="куди писати .onnx і lab4_results.json")
    ap.add_argument("--ranges-only", action="store_true", help="лише поділ, експорт і діапазони каналів (п.4, для прогнозу)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fp32 = args.out / "lab4_fp32.onnx"
    prep = args.out / "lab4_fp32_prep.onnx"
    int8 = args.out / "lab4_int8.onnx"
    int8_pt = args.out / "lab4_int8_per_tensor.onnx"
    res = {}

    rows = read_split(args.split)
    res["split_control"] = check_split(rows)
    print("Поділ:", res["split_control"])

    model, ckpt = load_model(args.model)
    img_size = int(ckpt["img_size"])
    res["model"] = {"path": str(args.model), "regime": ckpt["regime"], "seed": ckpt["seed"],
                    "classes": list(ckpt["classes"]), "img_size": img_size}

    export_sec = export_onnx(model, img_size, fp32)
    ranges = conv_ranges(fp32)
    summary = ranges_summary(ranges)
    print(f"Експорт: {export_sec:.2f} с. Діапазони каналів: медіана r = {summary['median_r']:.2f} "
          f"({summary['median_bits']:.2f} біта)")
    for x in summary["top3"]:
        print(f"  {x['node']}: r = {x['r']:.2f}")
    if args.ranges_only:
        return

    # п.1 експорт і перевірка відповідності
    test_rows = [r for r in rows if r["part"] == "test"]
    y = np.array([CLASSES.index(r["label"]) for r in test_rows])
    x_test = load_images(args.data, test_rows, img_size)
    z_pt = torch_logits(model, x_test)
    sess32 = session(fp32)
    z32 = onnx_logits(sess32, x_test)
    res["export"] = {
        "export_sec": export_sec,
        "max_abs_logit_diff": float(np.abs(z32 - z_pt).max()),
        "class_match": float((z32.argmax(1) == z_pt.argmax(1)).mean()),
        "macro_f1_pytorch": macro_f1(y, z_pt.argmax(1)),
        "macro_f1_onnx_fp32": macro_f1(y, z32.argmax(1)),
        "ops": op_counts(fp32),
    }
    print("П.1:", res["export"])

    # п.2 калібрування і квантизація
    calib = calibration_rows(rows)
    calib_x = load_images(args.data, calib, img_size)
    counts = Counter(r["label"] for r in calib)
    t0 = time.perf_counter()
    quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
    prep_sec = time.perf_counter() - t0
    quant_sec = quantize(prep, int8, calib_x, per_channel=True)
    res["calibration"] = {"count": len(calib), "name_sum": name_sum(calib),
                          "by_class": {c: counts[c] for c in CLASSES}, "files": [r["file"] for r in calib]}
    res["quantization"] = {"pre_process_sec": prep_sec, "quantize_static_sec": quant_sec,
                           "total_sec": prep_sec + quant_sec}
    print("П.2:", {k: v for k, v in res["calibration"].items() if k != "files"}, res["quantization"])

    # п.3 якість
    sess8 = session(int8)
    p32 = z32.argmax(1)
    p8 = onnx_logits(sess8, x_test).argmax(1)
    acc32 = float((p32 == y).mean())
    res["quality"] = {"n": len(y), "fp32": quality_row(y, p32, p32), "int8": quality_row(y, p8, p32),
                      "se_single_model_acc": float(np.sqrt(acc32 * (1 - acc32) / len(y)))}
    print("П.3:", res["quality"])

    # п.4 дослід із потензорними вагами
    t0 = time.perf_counter()
    quantize(prep, int8_pt, calib_x, per_channel=False)
    pt_sec = time.perf_counter() - t0
    p8pt = onnx_logits(session(int8_pt), x_test).argmax(1)
    res["per_tensor"] = {"ranges": ranges, **summary, "quantize_static_sec": pt_sec,
                         "quality": quality_row(y, p8pt, p32)}
    print("П.4:", res["per_tensor"]["quality"])

    # п.5 затримка
    x1 = np.ascontiguousarray(x_test[:1])
    res["latency"] = {"input_file": test_rows[0]["file"], "rounds": ROUNDS, "warmup": WARMUP, "measurements": N_MEAS,
                      **latency({"fp32": sess32, "int8": sess8}, x1)}
    res["file_size_mb"] = {"fp32": fp32.stat().st_size / 1e6, "int8": int8.stat().st_size / 1e6,
                           "int8_per_tensor": int8_pt.stat().st_size / 1e6}
    res["runtime_ops"] = {"fp32": runtime_ops(fp32), "int8": runtime_ops(int8)}
    for k in ("fp32", "int8"):
        lat = res["latency"][k]
        print(f"П.5 {k}: {res['file_size_mb'][k]:.2f} МБ, p50 {lat['p50_ms']:.2f} мс, p95 {lat['p95_ms']:.2f} мс, "
              f"раунди {[round(v, 2) for v in lat['p50_by_round_ms']]}")
    print(f"Прискорення p50: {res['latency']['speedup_p50']:.2f}, виміряно: {res['latency']['change_measured']}")

    res["environment"] = environment()
    out = args.out / "lab4_results.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Записано", out)


if __name__ == "__main__":
    main()
