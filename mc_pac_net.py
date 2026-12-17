"MC-PAC Net"
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pywt
import torch
import torch_dct
from imblearn.under_sampling import RandomUnderSampler
from scipy.signal import butter, filtfilt, iirnotch, lfilter
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from timm.models.layers import DropPath, trunc_normal_
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent

# Supply raw CSV files through --data-dir; this script does not read or create HDF5 files.
OUTPUT_ROOT = ROOT.parent / "full_model_outputs_raw_csv"
EXPECTED_RECORDS = 12

# Input and partition settings match the train_only_p95 window-level experiment.
SAMPLE_RATE = 1000
HIGHPASS_HZ = 0.5
HIGHPASS_ORDER = 2
NOTCH_HZ = 50
NOTCH_Q = 30
SPIKE_BAND_HZ = (1.0, 70.0)
RIPPLE_BAND_HZ = (80.0, 250.0)
BANDPASS_ORDER = 4
LABEL_CORE_SAMPLES = 200
WINDOW_STEP_SAMPLES = 100
WINDOW_BUFFER_SAMPLES = 50
WAVELET = "morl"
IMAGE_SIZE = (224, 224)
CWT_SCALE_RANGE = (1, 128)
LABEL_OVERLAP_THRESHOLD = 0.7
SPLIT_RATIOS = (0.6, 0.2, 0.2)
BASELINE_TO_RONS_RATIO = 5
BALANCING_SEED = 42
SEEDS = (42, 43, 44, 45, 46)
CHANNEL_SCALE_FACTORS = (1.0, 3.0, 3.0)  # R, G, B
NORMALIZATION_EPS = 1e-6

# Model: Stage 0 uses standard ConvNeXt blocks; Stages 1-3 use FCA blocks.
IN_CHANNELS = 3
NUM_CLASSES = 2
STAGE_DEPTHS = (3, 3, 9, 3)
STAGE_CHANNELS = (96, 192, 384, 768)
DCT_REDUCTION = 8
DROP_PATH_RATE = 0.1
LAYER_SCALE_INIT = 1e-6
SPIKE_KERNEL = 13
RIPPLE_KERNEL = 3
RIPPLE_LEAKY_SLOPE = 0.1
SPIKE_BIAS_INIT = -1.5
RAW_GAIN_INIT = 2.0
GAIN_OFFSET = 0.1

# Loss, optimization, and checkpoint selection.
FOCAL_ALPHA = 0.5
FOCAL_GAMMA = 2.0
GATE_BETA = 0.2
LAMBDA_GATE = 0.7
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
ADAM_BETAS = (0.9, 0.999)
COSINE_MIN_LR_FACTOR = 0.01
GRAD_CLIP_NORM = 1.0
NUM_WORKERS = 0  # Recompute the CWT for each sample without a disk cache.
CHECKPOINT_METRIC = "validation_accuracy"


# Full Model: spike-conditioned gate + 1D-DCT FCA-ConvNeXt.
class PACConstrainedFocalLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets, raw_gate):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        alpha = torch.where(targets == 1, FOCAL_ALPHA, 1 - FOCAL_ALPHA)
        focal_loss = (alpha * (1 - pt).pow(FOCAL_GAMMA) * ce).mean()

        flat_gate = raw_gate.reshape(raw_gate.size(0), -1)
        gate_max = flat_gate.max(dim=1).values
        gate_mean = flat_gate.mean(dim=1)
        positive_loss = (1 - gate_max).pow(2) + GATE_BETA * gate_mean
        negative_loss = gate_mean.pow(2)
        gate_loss = torch.where(targets == 1, positive_loss, negative_loss).mean()
        return focal_loss + LAMBDA_GATE * gate_loss


class FcaLayer(nn.Module):
    def __init__(self, channels, reduction=DCT_REDUCTION):
        super().__init__()
        self.channels = channels
        self.k = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(self.k, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        descriptor = x.mean(dim=(2, 3))
        coefficients = torch_dct.dct(descriptor, norm="ortho")[:, : self.k]
        weights = self.fc(coefficients).unsqueeze(-1).unsqueeze(-1)
        return x * weights.expand_as(x)


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        if self.data_format == "channels_first":
            mean = x.mean(1, keepdim=True)
            variance = (x - mean).pow(2).mean(1, keepdim=True)
            x = (x - mean) / torch.sqrt(variance + self.eps)
            return self.weight[:, None, None] * x + self.bias[:, None, None]
        raise ValueError(f"Unknown data format: {self.data_format}")


class PacModulationLayer(nn.Module):
    def __init__(self, channels=IN_CHANNELS):
        super().__init__()
        self.spike_encoder = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=SPIKE_KERNEL,
                      padding=SPIKE_KERNEL // 2, bias=True),
            nn.Sigmoid(),
        )
        self.ripple_encoder = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=RIPPLE_KERNEL,
                      padding=RIPPLE_KERNEL // 2, bias=False),
            nn.LeakyReLU(RIPPLE_LEAKY_SLOPE),
        )
        self.fusion = nn.Conv2d(3, channels, kernel_size=1)
        self.raw_scale = nn.Parameter(torch.tensor(RAW_GAIN_INIT))

    def forward(self, x):
        ripple_input = x[:, 0:1]
        spike_input = x[:, 2:3]
        raw_gate = self.spike_encoder(spike_input)
        ripple_feature = self.ripple_encoder(ripple_input)
        projected_gate = raw_gate.max(dim=2, keepdim=True).values.expand_as(raw_gate)
        gain = F.softplus(self.raw_scale) + GAIN_OFFSET
        enhanced = x.clone()
        enhanced[:, 0:1] = ripple_input + gain * ripple_feature * projected_gate
        return self.fusion(enhanced), raw_gate


class Block(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=LAYER_SCALE_INIT):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.dwconv(x).permute(0, 2, 3, 1)
        x = self.pwconv2(self.act(self.pwconv1(self.norm(x))))
        if self.gamma is not None:
            x = self.gamma * x
        return residual + self.drop_path(x.permute(0, 3, 1, 2))


class FcaConvNeXtBlock(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=LAYER_SCALE_INIT,
                 reduction=DCT_REDUCTION):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first")
        self.fca = FcaLayer(dim, reduction=reduction)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.fca(self.norm(self.dwconv(x)))
        x = x.permute(0, 2, 3, 1)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        if self.gamma is not None:
            x = self.gamma * x
        return residual + self.drop_path(x.permute(0, 3, 1, 2))


class ConvNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        dims = STAGE_CHANNELS
        depths = STAGE_DEPTHS
        self.pac_module = PacModulationLayer(channels=IN_CHANNELS)
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(IN_CHANNELS, dims[0], kernel_size=4, stride=4),
                LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
            )
        ])
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            ))

        self.stages = nn.ModuleList()
        drop_rates = [x.item() for x in torch.linspace(0, DROP_PATH_RATE, sum(depths))]
        offset = 0
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            block_type = Block if i == 0 else FcaConvNeXtBlock
            blocks = [block_type(dim=dim, drop_path=drop_rates[offset + j],
                                 layer_scale_init_value=LAYER_SCALE_INIT)
                      for j in range(depth)]
            self.stages.append(nn.Sequential(*blocks))
            offset += depth

            # Preserve the original initialization order after each stage is built.
            self.norm = LayerNorm(dims[-1], eps=1e-6)
            self.head = nn.Linear(dims[-1], NUM_CLASSES)
            self.apply(self._init_weights)
            nn.init.xavier_normal_(self.pac_module.spike_encoder[0].weight)
            nn.init.constant_(self.pac_module.spike_encoder[0].bias, SPIKE_BIAS_INIT)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward_features(self, x):
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = stage(downsample(x))
        return x

    def forward(self, x):
        x, raw_gate = self.pac_module(x)
        x = self.forward_features(x).mean(dim=(-2, -1))
        logits = self.head(self.norm(x))
        return logits, raw_gate


def create_convnext_tiny():
    return ConvNeXt()


# Raw-CSV preprocessing, on-the-fly CWT, training and inference.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def construct_channels(window):
    """Construct ripple (R), broadband (G), and spike (B) channels."""
    if len(window) < 10 or np.all(window == 0):
        return np.zeros((3, len(window)), dtype=np.float32)
    nyquist = SAMPLE_RATE / 2
    b_spike, a_spike = butter(BANDPASS_ORDER,
                              [SPIKE_BAND_HZ[0] / nyquist, SPIKE_BAND_HZ[1] / nyquist],
                              btype="band")
    b_ripple, a_ripple = butter(BANDPASS_ORDER,
                                [RIPPLE_BAND_HZ[0] / nyquist, RIPPLE_BAND_HZ[1] / nyquist],
                                btype="band")
    spike = filtfilt(b_spike, a_spike, window)
    ripple = filtfilt(b_ripple, a_ripple, window)
    return np.stack((ripple, window, spike)).astype(np.float32)


def preprocess_csv(path, require_labels=True):
    """Filter the full record, then form 300-ms windows with 200-ms labeling cores."""
    frame = pd.read_csv(path, header=0)
    if frame.shape[1] < (3 if require_labels else 2):
        raise ValueError(f"CSV has too few columns: {path}")
    amplitude = frame.iloc[:, 1].to_numpy()
    amplitude = amplitude - np.mean(amplitude)
    b_high, a_high = butter(HIGHPASS_ORDER, HIGHPASS_HZ / (SAMPLE_RATE / 2), btype="high")
    amplitude = filtfilt(b_high, a_high, amplitude)
    b_notch, a_notch = iirnotch(NOTCH_HZ / (SAMPLE_RATE / 2), NOTCH_Q)
    amplitude = lfilter(b_notch, a_notch, amplitude)
    if require_labels:
        labels = np.asarray([
            int(isinstance(value, str) and "rons" in value.lower().strip())
            for value in frame.iloc[:, 2].to_numpy()
        ], dtype=np.uint8)
    else:
        labels = np.zeros(len(amplitude), dtype=np.uint8)

    windows, window_labels = [], []
    full_width = LABEL_CORE_SAMPLES + 2 * WINDOW_BUFFER_SAMPLES
    for start in range(0, len(amplitude) - LABEL_CORE_SAMPLES + 1, WINDOW_STEP_SAMPLES):
        stop = start + LABEL_CORE_SAMPLES
        positive_fraction = np.sum(labels[start:stop]) / LABEL_CORE_SAMPLES
        left = start - WINDOW_BUFFER_SAMPLES
        right = stop + WINDOW_BUFFER_SAMPLES
        raw = amplitude[max(0, left):min(len(amplitude), right)]
        if left < 0 or right > len(amplitude):
            raw = np.pad(raw, (max(0, -left), max(0, right - len(amplitude))), mode="constant")
        if len(raw) != full_width:
            continue
        windows.append(construct_channels(raw))
        window_labels.append(int(positive_fraction >= LABEL_OVERLAP_THRESHOLD))
    if not windows:
        raise ValueError(f"No windows were generated: {path}")
    return np.stack(windows), np.asarray(window_labels, dtype=np.uint8)


def load_raw_records(data_dir):
    """Read raw CSV files and keep three-channel windows in memory."""
    source_files = sorted(Path(data_dir).glob("*.csv"))
    if len(source_files) != EXPECTED_RECORDS:
        raise ValueError(f"Expected {EXPECTED_RECORDS} CSV files, found {len(source_files)}")
    records = {}
    for source in source_files:
        key = source.stem
        windows, labels = preprocess_csv(source)
        records[key] = {
            "patient": source.name.split("_", 1)[0],
            "name": source.name,
            "windows": windows,
            "labels": labels,
        }
        print(f"Processed {source.name}: {len(labels)} windows", flush=True)
    return records


def all_entries(records):
    entries = []
    for key, item in records.items():
        labels = item["labels"]
        entries.extend((key, int(i), item["patient"], int(label))
                       for i, label in enumerate(labels))
    return entries


def undersample_before_split(entries):
    labels = np.asarray([entry[3] for entry in entries], dtype=np.uint8)
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    if positives == 0:
        raise ValueError("No positive RonS windows were found")
    if negatives <= BASELINE_TO_RONS_RATIO * positives:
        return entries
    sampler = RandomUnderSampler(
        sampling_strategy={0: BASELINE_TO_RONS_RATIO * positives, 1: positives},
        random_state=BALANCING_SEED,
    )
    selected, _ = sampler.fit_resample(np.arange(len(entries)).reshape(-1, 1), labels)
    return [entries[int(i)] for i in selected.ravel()]


def split_60_20_20(labels, seed):
    """Reproduce the original class-wise shuffle and 60/20/20 split."""
    labels = np.asarray(labels)
    rng = np.random.RandomState(seed)
    groups = {"train": [], "val": [], "test": []}
    for value in (0, 1):
        indices = np.flatnonzero(labels == value)
        rng.shuffle(indices)
        first = int(len(indices) * SPLIT_RATIOS[0])
        second = first + int(len(indices) * SPLIT_RATIOS[1])
        for key, part in zip(groups, (indices[:first], indices[first:second], indices[second:])):
            groups[key].extend(int(index) for index in part)
    for key in groups:
        rng.shuffle(groups[key])
    return groups


def fit_training_scales(train_entries, records, batch_size=256):
    """Fit P95 from the maximum absolute time-domain amplitude of training windows."""
    by_record = defaultdict(list)
    for key, window_index, _, _ in train_entries:
        by_record[key].append(window_index)
    peaks = []
    raw_max = 0.0
    for key, indices in by_record.items():
        windows = records[key]["windows"]
        for start in range(0, len(indices), batch_size):
            selected = np.asarray(windows[np.asarray(indices[start:start + batch_size])])
            if selected.ndim != 3 or selected.shape[1] != IN_CHANNELS:
                raise ValueError(f"Unexpected window shape: {key}, {selected.shape}")
            batch_peaks = np.abs(selected).max(axis=2)
            raw_max = max(raw_max, float(batch_peaks.max()))
            peaks.append(batch_peaks)
    unit_factor = 1e6 if raw_max < 0.1 else 1.0
    p95 = np.percentile(np.concatenate(peaks, axis=0), 95, axis=0)
    denominators = p95 * unit_factor * np.asarray(CHANNEL_SCALE_FACTORS) + NORMALIZATION_EPS
    return unit_factor, denominators.tolist(), p95.tolist()


def cwt_image(window, unit_factor, denominators):
    """Compute a three-channel CWT on every call using the original settings."""
    scales = np.geomspace(CWT_SCALE_RANGE[0], CWT_SCALE_RANGE[1], num=IMAGE_SIZE[0])
    raw_image = np.empty((IN_CHANNELS, *IMAGE_SIZE), dtype=np.float32)
    for channel in range(IN_CHANNELS):
        coefficients, _ = pywt.cwt(window[channel], scales, WAVELET,
                                   sampling_period=1.0 / SAMPLE_RATE)
        magnitude = np.abs(coefficients)
        if magnitude.shape != IMAGE_SIZE:
            magnitude = cv2.resize(magnitude, (IMAGE_SIZE[1], IMAGE_SIZE[0]),
                                   interpolation=cv2.INTER_LINEAR)
        raw_image[channel] = magnitude.astype(np.float32)
    denominator_array = np.asarray(denominators, dtype=np.float32).reshape(IN_CHANNELS, 1, 1)
    return np.clip(raw_image * unit_factor / denominator_array, 0, 1).astype(np.float32)


class OnTheFlyCWTDataset(Dataset):
    def __init__(self, entries, records, unit_factor, denominators):
        self.entries = entries
        self.records = records
        self.unit_factor = unit_factor
        self.denominators = denominators

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        key, window, _, label = self.entries[index]
        image = cwt_image(self.records[key]["windows"][window],
                          self.unit_factor, self.denominators)
        return torch.from_numpy(image), torch.tensor(label, dtype=torch.long)


def evaluate(model, loader, device, entries=None, records=None, prediction_path=None):
    model.eval()
    true_labels, predicted_labels, probabilities = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            logits, _ = model(images.to(device))
            prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probabilities.extend(prob.tolist())
            predicted_labels.extend((prob >= 0.5).astype(int).tolist())
            true_labels.extend(labels.numpy().astype(int).tolist())
    tn, fp, fn, tp = confusion_matrix(true_labels, predicted_labels, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision": float(precision_score(true_labels, predicted_labels, zero_division=0)),
        "recall": float(recall_score(true_labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(true_labels, predicted_labels, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if prediction_path is not None:
        if entries is None or records is None or len(entries) != len(true_labels):
            raise ValueError("Saving window predictions requires matching entries and records")
        with prediction_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(["patient_id", "record_id", "label", "probability_rons", "prediction"])
            for entry, label, prob, pred in zip(entries, true_labels, probabilities, predicted_labels):
                writer.writerow([entry[2], records[entry[0]]["name"], label, prob, pred])
    return metrics


def save_summary(results):
    with (OUTPUT_ROOT / "all_runs.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    row = {"method": "full_model", "n": len(results), "parameters": results[0]["parameters"]}
    for metric in ("accuracy", "precision", "recall", "f1", "specificity"):
        values = [result[metric] for result in results]
        row[f"{metric}_mean"] = float(np.mean(values))
        row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    with (OUTPUT_ROOT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def train_one(seed, entries_by_split, records, unit_factor, denominators, p95, indices):
    set_seed(seed)
    run_dir = OUTPUT_ROOT / f"seed_{seed}"
    models_dir = run_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    split_counts = {name: dict(Counter(entry[3] for entry in entries))
                    for name, entries in entries_by_split.items()}
    manifest = {
        "seed": seed, "indices": indices, "split_counts": split_counts,
        "normalization_fit_split": "train",
        "normalization_fit_count": len(entries_by_split["train"]),
        "training_time_domain_p95": p95,
        "unit_factor": unit_factor, "training_scales": denominators,
    }
    (run_dir / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    datasets = {name: OnTheFlyCWTDataset(entries, records, unit_factor, denominators)
                for name, entries in entries_by_split.items()}
    loaders = {name: DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=(name == "train"),
                                num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
               for name, dataset in datasets.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_convnext_tiny().to(device)
    criterion = PACConstrainedFocalLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY, betas=ADAM_BETAS)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=LEARNING_RATE * COSINE_MIN_LR_FACTOR)

    best_accuracy = -1.0
    best_epoch = 0
    best_validation_f1 = 0.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for images, labels in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, raw_gate = model(images)
            loss = criterion(logits, labels, raw_gate)
            loss.backward()
            if GRAD_CLIP_NORM > 0:
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            losses.append(loss.item())

        validation = evaluate(model, loaders["val"], device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "validation_accuracy": validation["accuracy"],
                        "validation_f1": validation["f1"],
                        "learning_rate": scheduler.get_last_lr()[0]})
        print(f"seed={seed} epoch={epoch}/{EPOCHS} loss={history[-1]['train_loss']:.4f} "
              f"val_acc={validation['accuracy']:.4f} val_f1={validation['f1']:.4f}", flush=True)
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            best_validation_f1 = validation["f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), models_dir / "best_model_weights.pth")

    (run_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model.load_state_dict(torch.load(models_dir / "best_model_weights.pth",
                                     map_location=device, weights_only=True))
    test = evaluate(model, loaders["test"], device, entries_by_split["test"],
                    records, run_dir / "test_predictions.csv")
    result = {"seed": seed, "method": "full_model",
              "parameters": sum(p.numel() for p in model.parameters()),
              "best_epoch": best_epoch, "validation_f1": best_validation_f1, **test}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"seed={seed} best_epoch={best_epoch} test_f1={test['f1']:.4f}", flush=True)
    return result


def train_from_csv(data_dir):
    records = load_raw_records(data_dir)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "data_dir": str(Path(data_dir).resolve()),
        "seeds": list(SEEDS), "epochs": EPOCHS,
        "lambda_gate": LAMBDA_GATE,
        "cwt_source": "computed_per_sample_from_csv_windows",
        "wavelet": WAVELET,
        "cwt_scales": [CWT_SCALE_RANGE[0], CWT_SCALE_RANGE[1], IMAGE_SIZE[0]],
        "split": "repeated stratified window 60/20/20",
        "balance_before_split": True,
        "normalization_fit_split": "train",
        "normalization_peak_domain": "time_domain_window_max",
        "checkpoint_selection": CHECKPOINT_METRIC,
    }
    protocol_path = OUTPUT_ROOT / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("The output directory has different settings; change OUTPUT_ROOT above")
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    source_entries = all_entries(records)
    balanced_entries = undersample_before_split(source_entries)
    results = []
    for seed in SEEDS:
        indices = split_60_20_20([entry[3] for entry in balanced_entries], seed)
        split_entries = {name: [balanced_entries[i] for i in part] for name, part in indices.items()}
        unit_factor, denominators, p95 = fit_training_scales(split_entries["train"], records)
        results.append(train_one(seed, split_entries, records,
                                 unit_factor, denominators, p95, indices))
        save_summary(results)
    print(f"Completed: {OUTPUT_ROOT / 'summary.csv'}", flush=True)


def load_packaged_model(checkpoint_path, device=None):
    """Load a packaged model with its training-derived normalization parameters."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    package = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if package.get("format_version") != 1:
        raise ValueError("Unsupported model package version")
    preprocessing = package["preprocessing"]
    expected = {"sample_rate": SAMPLE_RATE, "wavelet": WAVELET,
                "image_size": list(IMAGE_SIZE),
                "cwt_scales": [CWT_SCALE_RANGE[0], CWT_SCALE_RANGE[1], IMAGE_SIZE[0]],
                "highpass": {"type": "Butterworth", "order": HIGHPASS_ORDER,
                             "cutoff_hz": HIGHPASS_HZ, "phase": "forward_backward"},
                "notch": {"type": "IIR", "frequency_hz": NOTCH_HZ,
                          "Q": NOTCH_Q, "phase": "single_forward"},
                "bandpass": {"type": "Butterworth", "order": BANDPASS_ORDER,
                             "spike_hz": list(SPIKE_BAND_HZ),
                             "ripple_hz": list(RIPPLE_BAND_HZ),
                             "phase": "forward_backward"},
                "channel_scale_factors": list(CHANNEL_SCALE_FACTORS),
                "label_overlap_threshold": LABEL_OVERLAP_THRESHOLD}
    for key, value in expected.items():
        if preprocessing.get(key) != value:
            raise ValueError(f"Preprocessing parameter differs from the model package: {key}")
    model = create_convnext_tiny().to(device)
    model.load_state_dict(package["model_state_dict"])
    model.eval()
    return model, preprocessing, device


def predict_csv(csv_path, output_path, checkpoint_path=None):
    """Generate CWT images from a raw CSV and predict each window."""
    checkpoint_path = checkpoint_path or ROOT / "mc_pac_net_seed46.pth"
    model, preprocessing, device = load_packaged_model(checkpoint_path)
    windows, _ = preprocess_csv(csv_path, require_labels=False)
    record_key = Path(csv_path).stem
    records = {record_key: {"name": Path(csv_path).name, "windows": windows}}
    entries = [(record_key, i, "", 0) for i in range(len(windows))]
    dataset = OnTheFlyCWTDataset(entries, records,
                                  preprocessing["unit_factor"],
                                  preprocessing["training_scales"])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["window_index", "start_seconds", "probability_rons", "prediction"])
        index = 0
        with torch.no_grad():
            for images, _ in loader:
                logits, _ = model(images.to(device))
                probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                for probability in probabilities:
                    writer.writerow([index, index * WINDOW_STEP_SAMPLES / SAMPLE_RATE,
                                     float(probability), int(probability >= 0.5)])
                    index += 1
    print(f"Saved predictions for {index} windows to {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="MC-PAC Net: train or predict with CWT computed from raw CSV")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="train from raw CSV files in --data-dir")
    mode.add_argument("--predict", type=Path, metavar="CSV", help="predict from one raw CSV file")
    parser.add_argument("--data-dir", type=Path, help="directory containing raw training CSV files")
    parser.add_argument("--output", type=Path, help="path for the prediction CSV")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "mc_pac_net_seed46.pth", help="packaged model checkpoint")
    args = parser.parse_args()
    if args.train:
        if args.data_dir is None:
            parser.error("--train requires --data-dir")
        train_from_csv(args.data_dir)
    else:
        if args.output is None:
            parser.error("--predict requires --output")
        predict_csv(args.predict, args.output, args.checkpoint)


if __name__ == "__main__":
    main()

