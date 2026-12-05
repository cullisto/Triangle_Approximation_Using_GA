"""Frozen LPIPS v0.1 with a cached reference and batched RGB candidates."""

import importlib.metadata
import os
from pathlib import Path

import numpy as np


class LPIPSLoss:
    __name__ = "lpips"

    def __init__(self, device="auto", net="alex", batch_size=50, threads=4):
        try:
            import torch
            import lpips
        except ImportError as exc:
            raise ImportError("LPIPS requires torch, torchvision and lpips; install the perceptual extra.") from exc
        if batch_size < 1 or threads < 1:
            raise ValueError("batch_size and threads must be positive")
        if net not in ("alex", "vgg", "squeeze"):
            raise ValueError("Unknown LPIPS backbone")
        if device not in ("cpu", "cuda", "auto"):
            raise ValueError("device must be cpu, cuda or auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch environment; use cpu or a GPU Colab runtime")
        os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parents[1] / "Out/model-cache"))
        torch.set_num_threads(threads)
        self.torch, self.lpips = torch, lpips
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model = lpips.LPIPS(net=net, version="0.1", verbose=False).to(self.device).eval()
        self.model.requires_grad_(False)
        self._reference = None
        self.metadata = {"name": "lpips", "net": net, "version": "0.1", "device": device,
                         "gpu": torch.cuda.get_device_name(self.device) if device == "cuda" else None,
                         "batch_size": batch_size, "threads": torch.get_num_threads(), "dtype": "float32",
                         "reference_features_cached": True,
                         "packages": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "lpips")}}

    def tensor(self, images):
        """RGB [0,255], NHWC -> float32 NCHW [-1,1], without resizing."""
        array = np.asarray(images, dtype=np.float32)
        if array.ndim != 4 or array.shape[-1] != 3 or array.shape[0] == 0:
            raise ValueError("Expected a non-empty NHWC RGB image batch")
        return self.torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().to(self.device).div_(127.5).sub_(1)

    def prepare(self, target):
        target = np.asarray(target)
        if target.ndim != 3 or target.shape[-1] != 3:
            raise ValueError("Expected an HWC RGB reference image")
        if self._reference is None or not np.array_equal(self._reference, target):
            with self.torch.inference_mode():
                self.reference_tensor = self.tensor(target[None])
                features = self.model.net(self.model.scaling_layer(self.reference_tensor))
                self.reference_features = [self.lpips.normalize_tensor(f) for f in features]
            self._reference = target.copy()

    def batch(self, target, images):
        self.prepare(target)
        images = np.asarray(images)
        if images.ndim != 4 or images.shape[1:] != self._reference.shape or images.shape[0] == 0:
            raise ValueError("Candidates must be a non-empty batch with the reference image's HWC shape")
        output = []
        with self.torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                candidates = self.tensor(images[start:start + self.batch_size])
                features = self.model.net(self.model.scaling_layer(candidates))
                scores = self.torch.zeros(len(candidates), device=self.device)
                for ref, feature, calibration in zip(self.reference_features, features, self.model.lins):
                    delta = self.lpips.normalize_tensor(feature) - ref
                    scores += calibration(delta.square()).mean(dim=(1, 2, 3))
                output.append(scores.cpu().numpy())
        return np.concatenate(output).astype(np.float64)

    def __call__(self, target, approx):
        return float(self.batch(target, np.asarray(approx)[None])[0])

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

