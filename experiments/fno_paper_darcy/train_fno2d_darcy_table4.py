"""
Train the original FNO-2D Darcy Flow setup aligned with Table 4 in
Li et al., "Fourier Neural Operator for Parametric Partial Differential
Equations".

Expected official data files:
  data/piececonst_r421_N1024_smooth1.mat
  data/piececonst_r421_N1024_smooth2.mat

The default configuration matches the commonly used original Darcy script:
  resolution s=85, r=5, ntrain=1000, ntest=100, modes=12, width=32,
  epochs=500, batch_size=20, lr=1e-3, scheduler step=100, gamma=0.5.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "checkpoints" / "fno_paper_darcy"


@dataclass
class ExperimentConfig:
    data_root: str
    train_path: str
    test_path: str
    output_dir: str
    resolution: int = 85
    ntrain: int = 1000
    ntest: int = 100
    modes1: int = 12
    modes2: int = 12
    width: int = 32
    layers: int = 4
    padding: int = 9
    batch_size: int = 20
    epochs: int = 500
    learning_rate: float = 1e-3
    scheduler_step: int = 100
    scheduler_gamma: float = 0.5
    seed: int = 0
    device: str = "cuda"
    num_workers: int = 0
    save_every: int = 50


class MatReader:
    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Missing Darcy .mat file: {self.file_path}\n"
                "Expected the original FNO Darcy files, for example "
                "piececonst_r421_N1024_smooth1.mat and "
                "piececonst_r421_N1024_smooth2.mat."
            )

        import scipy.io
        self.scipy_io = scipy.io
        try:
            scipy.io.whosmat(self.file_path)
            self.old_mat = True
        except NotImplementedError:
            import h5py
            self.data = h5py.File(self.file_path, "r")
            self.old_mat = False

    def read_field(self, field: str) -> torch.Tensor:
        if self.old_mat:
            data = self.scipy_io.loadmat(self.file_path, variable_names=[field])
            if field not in data:
                available = [item[0] for item in self.scipy_io.whosmat(self.file_path)]
                raise KeyError(f"Field '{field}' not found in {self.file_path}. Available keys: {available}")
            return torch.as_tensor(data[field], dtype=torch.float32)

        if field not in self.data:
            available = list(self.data.keys())
            raise KeyError(f"Field '{field}' not found in {self.file_path}. Available keys: {available}")

        x = self.data[field]
        x = x[()]
        x = np.transpose(x, axes=range(len(x.shape) - 1, -1, -1))

        return torch.tensor(x, dtype=torch.float32)


class UnitGaussianNormalizer:
    def __init__(self, x: torch.Tensor, eps: float = 1e-5):
        self.mean = torch.mean(x, dim=0)
        self.std = torch.std(x, dim=0)
        self.eps = eps

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.std + self.eps)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.std + self.eps) + self.mean

    def to(self, device: torch.device | str) -> "UnitGaussianNormalizer":
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.cpu(), "std": self.std.cpu(), "eps": self.eps}


class LpLoss:
    def __init__(self, d: int = 2, p: int = 2, size_average: bool = False, reduction: bool = True):
        self.d = d
        self.p = p
        self.size_average = size_average
        self.reduction = reduction

    def rel(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        num_examples = x.size(0)
        diff_norms = torch.norm(x.reshape(num_examples, -1) - y.reshape(num_examples, -1), self.p, dim=1)
        y_norms = torch.norm(y.reshape(num_examples, -1), self.p, dim=1)
        losses = diff_norms / y_norms.clamp_min(1e-12)

        if self.reduction:
            if self.size_average:
                return torch.mean(losses)
            return torch.sum(losses)
        return losses

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.rel(x, y)


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def compl_mul2d(input_tensor: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", input_tensor, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x_ft = torch.fft.rfft2(x)

        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            x.size(-2),
            x.size(-1) // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        out_ft[:, :, : self.modes1, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2],
            self.weights1,
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2],
            self.weights2,
        )

        return torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))


class FNO2d(nn.Module):
    def __init__(
        self,
        modes1: int,
        modes2: int,
        width: int,
        layers: int = 4,
        padding: int = 9,
    ):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.layers = layers
        self.padding = padding

        self.fc0 = nn.Linear(3, width)
        self.convs = nn.ModuleList([SpectralConv2d(width, width, modes1, modes2) for _ in range(layers)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    @staticmethod
    def get_grid(shape: torch.Size, device: torch.device) -> torch.Tensor:
        batch_size, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.linspace(0, 1, size_x, dtype=torch.float32, device=device)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat(batch_size, 1, size_y, 1)
        gridy = torch.linspace(0, 1, size_y, dtype=torch.float32, device=device)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat(batch_size, size_x, 1, 1)
        return torch.cat((gridx, gridy), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)
        x = F.pad(x, [0, self.padding, 0, self.padding])

        for layer_idx, (spectral, skip) in enumerate(zip(self.convs, self.ws)):
            x = spectral(x) + skip(x)
            if layer_idx != self.layers - 1:
                x = F.gelu(x)

        x = x[..., : -self.padding, : -self.padding]
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return x.squeeze(-1)


def resolution_to_stride(resolution: int) -> int:
    if resolution not in {85, 141, 211, 421}:
        raise ValueError("FNO Table 4 uses resolutions {85, 141, 211, 421}.")
    stride = (421 - 1) // (resolution - 1)
    if ((421 - 1) % (resolution - 1)) != 0:
        raise ValueError(f"Resolution {resolution} does not divide the 421 grid exactly.")
    return stride


def load_official_darcy(config: ExperimentConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    stride = resolution_to_stride(config.resolution)
    train_reader = MatReader(config.train_path)
    test_reader = MatReader(config.test_path)

    x_train = train_reader.read_field("coeff")[
        : config.ntrain, ::stride, ::stride
    ][:, : config.resolution, : config.resolution].clone()
    y_train = train_reader.read_field("sol")[
        : config.ntrain, ::stride, ::stride
    ][:, : config.resolution, : config.resolution].clone()
    x_test = test_reader.read_field("coeff")[
        : config.ntest, ::stride, ::stride
    ][:, : config.resolution, : config.resolution].clone()
    y_test = test_reader.read_field("sol")[
        : config.ntest, ::stride, ::stride
    ][:, : config.resolution, : config.resolution].clone()
    return x_train, y_train, x_test, y_test


def make_loaders(
    config: ExperimentConfig,
) -> tuple[DataLoader, DataLoader, UnitGaussianNormalizer, UnitGaussianNormalizer]:
    x_train, y_train, x_test, y_test = load_official_darcy(config)

    x_normalizer = UnitGaussianNormalizer(x_train)
    x_train = x_normalizer.encode(x_train)
    x_test = x_normalizer.encode(x_test)

    y_normalizer = UnitGaussianNormalizer(y_train)
    y_train = y_normalizer.encode(y_train)

    x_train = x_train.reshape(config.ntrain, config.resolution, config.resolution, 1)
    x_test = x_test.reshape(config.ntest, config.resolution, config.resolution, 1)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader, x_normalizer, y_normalizer


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    y_normalizer: UnitGaussianNormalizer,
    loss_fn: LpLoss,
    device: torch.device,
    ntest: int,
) -> float:
    model.eval()
    total_l2 = 0.0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            out = y_normalizer.decode(out)
            total_l2 += loss_fn(out, y).item()
    return total_l2 / ntest


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.StepLR,
    config: ExperimentConfig,
    epoch: int,
    best_test_l2: float,
    x_normalizer: UnitGaussianNormalizer,
    y_normalizer: UnitGaussianNormalizer,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_test_l2": best_test_l2,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": asdict(config),
            "x_normalizer": x_normalizer.state_dict(),
            "y_normalizer": y_normalizer.state_dict(),
        },
        path,
    )


def train(config: ExperimentConfig) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    device = torch.device(config.device if config.device == "cuda" and torch.cuda.is_available() else "cpu")
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    train_loader, test_loader, x_normalizer, y_normalizer = make_loaders(config)
    y_normalizer.to(device)

    model = FNO2d(
        modes1=config.modes1,
        modes2=config.modes2,
        width=config.width,
        layers=config.layers,
        padding=config.padding,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.scheduler_step,
        gamma=config.scheduler_gamma,
    )
    loss_fn = LpLoss(size_average=False)

    best_test_l2 = math.inf
    history: list[dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_mse = 0.0
        train_l2 = 0.0
        epoch_start = time.time()

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            mse = F.mse_loss(out, y)
            decoded_out = y_normalizer.decode(out)
            decoded_y = y_normalizer.decode(y)
            l2 = loss_fn(decoded_out, decoded_y)
            l2.backward()
            optimizer.step()

            train_mse += mse.item()
            train_l2 += l2.item()

        scheduler.step()
        train_mse /= len(train_loader)
        train_l2 /= config.ntrain
        test_l2 = evaluate(model, test_loader, y_normalizer, loss_fn, device, config.ntest)

        if test_l2 < best_test_l2:
            best_test_l2 = test_l2
            save_checkpoint(
                output_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                config,
                epoch,
                best_test_l2,
                x_normalizer,
                y_normalizer,
            )

        if config.save_every > 0 and epoch % config.save_every == 0:
            save_checkpoint(
                output_dir / f"epoch_{epoch:04d}.pt",
                model,
                optimizer,
                scheduler,
                config,
                epoch,
                best_test_l2,
                x_normalizer,
                y_normalizer,
            )

        row = {
            "epoch": epoch,
            "train_mse": train_mse,
            "train_l2": train_l2,
            "test_l2": test_l2,
            "best_test_l2": best_test_l2,
            "lr": scheduler.get_last_lr()[0],
            "epoch_seconds": time.time() - epoch_start,
        }
        history.append(row)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        print(
            f"epoch={epoch:04d} "
            f"train_mse={train_mse:.6e} "
            f"train_l2={train_l2:.6e} "
            f"test_l2={test_l2:.6e} "
            f"best={best_test_l2:.6e} "
            f"time={row['epoch_seconds']:.2f}s"
        )

    save_checkpoint(
        output_dir / "last.pt",
        model,
        optimizer,
        scheduler,
        config,
        config.epochs,
        best_test_l2,
        x_normalizer,
        y_normalizer,
    )

    return {
        "best_test_l2": best_test_l2,
        "output_dir": str(output_dir),
        "total_seconds": time.time() - start_time,
        "config": asdict(config),
    }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train original FNO-2D Darcy setup aligned to Table 4.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--test-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "s85_modes12_width32")
    parser.add_argument("--resolution", type=int, default=85, choices=[85, 141, 211, 421])
    parser.add_argument("--ntrain", type=int, default=1000)
    parser.add_argument("--ntest", type=int, default=100)
    parser.add_argument("--modes1", type=int, default=12)
    parser.add_argument("--modes2", type=int, default=12)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--padding", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--scheduler-step", type=int, default=100)
    parser.add_argument("--scheduler-gamma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=50)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    data_root = args.data_root
    train_path = args.train_path or data_root / "piececonst_r421_N1024_smooth1.mat"
    test_path = args.test_path or data_root / "piececonst_r421_N1024_smooth2.mat"
    config = ExperimentConfig(
        data_root=str(data_root),
        train_path=str(train_path),
        test_path=str(test_path),
        output_dir=str(args.output_dir),
        resolution=args.resolution,
        ntrain=args.ntrain,
        ntest=args.ntest,
        modes1=args.modes1,
        modes2=args.modes2,
        width=args.width,
        layers=args.layers,
        padding=args.padding,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        scheduler_step=args.scheduler_step,
        scheduler_gamma=args.scheduler_gamma,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        save_every=args.save_every,
    )
    result = train(config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
