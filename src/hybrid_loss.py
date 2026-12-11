"""L = (1 - lambda) * RMSE / 255 + lambda * frozen LPIPS."""

import numpy as np


class HybridLoss:
    __name__ = "hybrid"

    def __init__(self, mix_lambda=0.5, device="auto", net="alex", batch_size=50,
                 threads=4, perceptual=None):
        self.mix_lambda = float(mix_lambda)
        if not np.isfinite(self.mix_lambda) or not 0 <= self.mix_lambda <= 1:
            raise ValueError("lambda must be finite and in [0, 1]")
        self.perceptual = perceptual
        if self.mix_lambda > 0 and self.perceptual is None:
            from lpips_loss import LPIPSLoss
            self.perceptual = LPIPSLoss(device=device, net=net, batch_size=batch_size, threads=threads)
        self.metadata = {"name": "hybrid", "lambda": self.mix_lambda,
                         "formula": "(1-lambda)*(RMSE/255)+lambda*LPIPS", "rmse_divisor": 255.0,
                         "lpips_active_for_search": self.mix_lambda > 0,
                         "lpips": self.perceptual.metadata if self.perceptual is not None else None}

    def batch(self, target, images):
        target = np.asarray(target, dtype=np.float64)
        images = np.asarray(images)
        if (target.ndim != 3 or target.shape[-1] != 3 or images.ndim != 4 or
                images.shape[0] == 0 or images.shape[1:] != target.shape):
            raise ValueError("Expected an HWC RGB reference and a matching non-empty NHWC batch")
        if self.mix_lambda == 1:
            return self.perceptual.batch(target, images)
        difference = images.astype(np.float64) - target
        normalized = np.sqrt(np.mean(difference ** 2, axis=(1, 2, 3))) / 255.0
        if self.mix_lambda == 0:
            return normalized
        return (1 - self.mix_lambda) * normalized + self.mix_lambda * self.perceptual.batch(target, images)

    def __call__(self, target, approx):
        return float(self.batch(target, np.asarray(approx)[None])[0])
