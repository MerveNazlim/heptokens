"""PyTorch Lightning wrapper for VQ-VAE with ResidualVQ."""

import logging
from typing import Dict, Tuple
import re

import torch
import torch.nn.functional as F
from lightning import LightningModule
from vector_quantize_pytorch import ResidualVQ

from heptokens.models.coders import Decoder, Encoder
from heptokens.models.utils import ScheduledOptimiserMixin

log = logging.getLogger(__name__)


class LitVqVae(ScheduledOptimiserMixin, LightningModule):
    """Lightning Module wrapper for VQ-VAE with ResidualVQ.

    Args:
        encoder_hidden_dims: List of hidden dimensions for encoder MLP
        decoder_hidden_dims: List of hidden dimensions for decoder MLP
        codebook_size: Number of codes in each codebook
        codebook_dim: Dimension of each code
        num_quantizers: Number of residual quantizers
        commitment_weight: Weight for commitment loss
        learning_rate: Learning rate for optimizer
        reconstruction_weight: Weight for reconstruction loss
        data_sample: Sample data for initialization (optional, for compatibility)
        n_classes: Number of classes (optional, for compatibility)
        **kwargs: Additional arguments passed to ResidualVQ
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        codebook_size: int = 1024,
        codebook_dim: int = 256,
        num_quantizers: int = 8,
        commitment_weight: float = 1.0,
        learning_rate: float = 1e-3,
        reconstruction_weight: float = 1.0,
        optimizer=None,
        scheduler=None,
        feature_names: list[str] | None = None,
        feature_loss_weights: list[float] | None = None,
        data_codebook_init: bool = False,
        data_codebook_init_samples: int = 65536,
        data_codebook_init_quantizers: list[int] | None = None,
        dead_code_reset: bool = False,
        dead_code_reset_interval: int = 1000,
        dead_code_reset_min_count: int = 0,
        dead_code_reset_max_fraction: float = 0.25,
        dead_code_reset_quantizers: list[int] | None = None,
        dead_code_reset_sample_size: int = 4096,
        data_sample: torch.Tensor = None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.reconstruction_weight = reconstruction_weight
        self.feature_names = feature_names or []
        self.feature_loss_weights = feature_loss_weights

        # Infer input dimension from data_sample if provided
        if data_sample is not None:
            input_dim = data_sample["csts"].shape[-1]
        else:
            input_dim = 3  # Default for now

        # Declare encoder
        self.encoder = encoder(input_dim=input_dim, output_dim=codebook_dim)
        # Declare decoder
        self.decoder = decoder(input_dim=codebook_dim, output_dim=input_dim)

        # Vector quantization
        self.vector_quantization = ResidualVQ(
            dim=codebook_dim,
            codebook_size=codebook_size,
            num_quantizers=num_quantizers,
            commitment=commitment_weight,
        )
        self.register_buffer(
            "_dead_code_usage",
            torch.zeros(num_quantizers, codebook_size),
            persistent=False,
        )
        self.register_buffer(
            "_data_codebook_initialized",
            torch.tensor(not data_codebook_init, dtype=torch.bool),
            persistent=False,
        )
        self._data_codebook_init_samples: list[torch.Tensor] = []
        self._data_codebook_init_sample_count = 0
        self._dead_code_reset_sample: torch.Tensor | None = None

    @staticmethod
    def _metric_name(text: str) -> str:
        text = text.split("/")[-1]
        text = re.sub(r"[^A-Za-z0-9_]+", "_", text)
        return text.strip("_") or "feature"

    def _feature_name(self, idx: int) -> str:
        if idx < len(self.feature_names):
            return self._metric_name(str(self.feature_names[idx]))
        return f"feature_{idx}"

    def _reconstruction_loss_and_prediction(
        self,
        z_q: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        reconstruction = self.decode(z_q, batch)
        mask = batch["mask"].bool()
        reconstructed = reconstruction[mask]
        original = batch["csts"][mask]

        if self.feature_loss_weights is None:
            return F.l1_loss(reconstructed, original), reconstruction

        weights = torch.as_tensor(
            self.feature_loss_weights,
            device=reconstructed.device,
            dtype=reconstructed.dtype,
        )
        n_features = reconstructed.shape[-1]
        if weights.ndim != 1 or weights.numel() != n_features:
            raise ValueError(
                "feature_loss_weights must contain one value per input feature: "
                f"got {weights.numel()} weights for {n_features} features"
            )
        if not torch.isfinite(weights).all() or torch.any(weights <= 0):
            raise ValueError("feature_loss_weights must contain finite, positive values")

        # Preserve the overall reconstruction-loss scale so this changes only
        # relative feature importance, not its balance against commitment loss.
        weights = weights / weights.mean()
        reconstruction_loss = ((reconstructed - original).abs() * weights).mean()
        return reconstruction_loss, reconstruction

    def _log_feature_reconstruction(
        self,
        prefix: str,
        reconstruction: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> None:
        mask = batch["mask"].bool()
        original = batch["csts"][mask]
        reconstructed = reconstruction[mask]
        if original.numel() == 0:
            return

        residual = reconstructed - original
        mae = residual.abs().mean(dim=0)
        rmse = torch.sqrt((residual**2).mean(dim=0))
        bias = residual.mean(dim=0)
        for idx in range(original.shape[-1]):
            name = self._feature_name(idx)
            self.log(f"{prefix}/feature_mae/{name}", mae[idx], on_step=False, on_epoch=True)
            self.log(f"{prefix}/feature_rmse/{name}", rmse[idx], on_step=False, on_epoch=True)
            self.log(f"{prefix}/feature_bias/{name}", bias[idx], on_step=False, on_epoch=True)

    def _log_codebook_usage(self, prefix: str, indices: torch.Tensor) -> None:
        codebook_size = int(self.hparams.codebook_size)
        for quantizer_idx in range(indices.shape[-1]):
            values = indices[..., quantizer_idx]
            values = values[values >= 0]
            if values.numel() == 0:
                continue

            counts = torch.bincount(values, minlength=codebook_size).float()
            used = (counts > 0).sum().float()
            probs = counts[counts > 0] / counts.sum()
            entropy = -(probs * torch.log(probs)).sum()
            perplexity = torch.exp(entropy)

            self.log(
                f"{prefix}/codebook/q{quantizer_idx}_used_codes",
                used,
                on_step=False,
                on_epoch=True,
            )
            self.log(
                f"{prefix}/codebook/q{quantizer_idx}_used_fraction",
                used / codebook_size,
                on_step=False,
                on_epoch=True,
            )
            self.log(
                f"{prefix}/codebook/q{quantizer_idx}_perplexity",
                perplexity,
                on_step=False,
                on_epoch=True,
            )

    def _quantizers_to_reset(self) -> set[int]:
        configured = self.hparams.dead_code_reset_quantizers
        if configured is None:
            return {0}
        return {int(idx) for idx in configured}

    def _quantizers_to_initialize(self) -> set[int]:
        configured = self.hparams.data_codebook_init_quantizers
        if configured is None:
            return {0}
        return {int(idx) for idx in configured}

    @staticmethod
    def _assign_codebook_rows(tensor: torch.Tensor, indices: torch.Tensor, values: torch.Tensor) -> None:
        if tensor.ndim == 2:
            tensor.data[indices] = values.to(tensor.device, dtype=tensor.dtype)
        elif tensor.ndim == 3:
            tensor.data[:, indices, :] = values.to(tensor.device, dtype=tensor.dtype)

    @staticmethod
    def _assign_cluster_rows(tensor: torch.Tensor, indices: torch.Tensor, value: float = 1.0) -> None:
        if tensor.ndim == 1:
            tensor.data[indices] = value
        elif tensor.ndim == 2:
            tensor.data[:, indices] = value

    def _reset_layer_codes(
        self,
        layer: torch.nn.Module,
        dead_indices: torch.Tensor,
        replacements: torch.Tensor,
    ) -> int:
        codebook = getattr(layer, "_codebook", layer)
        row_attrs = ("embed", "codebook", "weight", "embed_avg", "ema_embed", "ema_embedding")
        cluster_attrs = ("cluster_size", "ema_cluster_size")
        touched = 0

        for attr in row_attrs:
            tensor = getattr(codebook, attr, None)
            if not torch.is_tensor(tensor) or tensor.ndim not in (2, 3):
                continue
            shape = (int(self.hparams.codebook_size), int(self.hparams.codebook_dim))
            if tensor.shape[-2:] == shape:
                self._assign_codebook_rows(tensor, dead_indices, replacements)
                touched += 1
            elif tensor.shape[-2:] == shape[::-1]:
                # Older quantizers store both embeddings and EMA sums as [D, K].
                self._assign_codebook_rows(tensor.transpose(-1, -2), dead_indices, replacements)
                touched += 1

        embedding = getattr(codebook, "embedding", None)
        if embedding is not None and hasattr(embedding, "weight"):
            self._assign_codebook_rows(embedding.weight, dead_indices, replacements)
            touched += 1

        for attr in cluster_attrs:
            tensor = getattr(codebook, attr, None)
            if torch.is_tensor(tensor) and tensor.shape[-1] == int(self.hparams.codebook_size):
                self._assign_cluster_rows(tensor, dead_indices)

        return touched

    def _track_dead_code_usage(
        self,
        z_e: torch.Tensor,
        indices: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> None:
        if not self.hparams.dead_code_reset:
            return

        mask = batch["mask"].bool()
        valid_z = z_e[mask].detach()
        if valid_z.numel() == 0:
            return

        sample_size = int(self.hparams.dead_code_reset_sample_size)
        if len(valid_z) > sample_size:
            selected = torch.randperm(len(valid_z), device=valid_z.device)[:sample_size]
            valid_z = valid_z[selected]
        self._dead_code_reset_sample = valid_z

        codebook_size = int(self.hparams.codebook_size)
        for quantizer_idx in range(indices.shape[-1]):
            values = indices[..., quantizer_idx]
            values = values[values >= 0]
            if values.numel() == 0:
                continue
            counts = torch.bincount(values, minlength=codebook_size).to(self._dead_code_usage)
            self._dead_code_usage[quantizer_idx] += counts

    @staticmethod
    def _initialization_permutation(n: int, device: torch.device) -> torch.Tensor:
        # Initialization must not advance the RNG used by training/shuffling.
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            return torch.randperm(n, device=device)

    def _collect_data_codebook_init_samples(
        self,
        z_e: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> None:
        if bool(self._data_codebook_initialized):
            return

        valid_z = z_e[batch["mask"].bool()].detach()
        if valid_z.numel() == 0:
            return

        target = max(
            int(self.hparams.data_codebook_init_samples),
            int(self.hparams.codebook_size),
        )
        remaining = target - self._data_codebook_init_sample_count
        if remaining <= 0:
            return
        if len(valid_z) > remaining:
            selected = self._initialization_permutation(len(valid_z), valid_z.device)[:remaining]
            valid_z = valid_z[selected]

        self._data_codebook_init_samples.append(valid_z)
        self._data_codebook_init_sample_count += len(valid_z)

    def _initialize_codebooks_from_data(self) -> int:
        if bool(self._data_codebook_initialized):
            return 0

        target = max(
            int(self.hparams.data_codebook_init_samples),
            int(self.hparams.codebook_size),
        )
        if self._data_codebook_init_sample_count < target:
            return 0

        layers = getattr(self.vector_quantization, "layers", None)
        if layers is None:
            log.warning("Data codebook initialization is enabled, but ResidualVQ layers were not found")
            return 0

        samples = torch.cat(self._data_codebook_init_samples, dim=0)
        codebook_size = int(self.hparams.codebook_size)
        selected = self._initialization_permutation(len(samples), samples.device)[:codebook_size]
        replacements = samples[selected]
        code_indices = torch.arange(codebook_size, device=samples.device)
        initialized = 0

        with torch.no_grad():
            for quantizer_idx, layer in enumerate(layers):
                if quantizer_idx not in self._quantizers_to_initialize():
                    continue
                touched = self._reset_layer_codes(layer, code_indices, replacements)
                if touched > 0:
                    initialized += codebook_size
                else:
                    log.warning(
                        "Data initialization found no writable codebook tensor for quantizer %s",
                        quantizer_idx,
                    )

        if initialized > 0:
            self._data_codebook_initialized.fill_(True)
            log.info(
                "Initialized %s codebook entries from %s encoder outputs at step %s",
                initialized,
                len(samples),
                self.global_step,
            )
        self._data_codebook_init_samples.clear()
        self._data_codebook_init_sample_count = 0
        return initialized

    def _reset_dead_codes(self) -> tuple[int, dict[int, dict[str, int]]]:
        sample = self._dead_code_reset_sample
        if sample is None or sample.numel() == 0:
            return 0, {}

        layers = getattr(self.vector_quantization, "layers", None)
        if layers is None:
            log.warning("Dead-code reset is enabled, but ResidualVQ layers were not found")
            return 0, {}

        min_count = int(self.hparams.dead_code_reset_min_count)
        max_fraction = float(self.hparams.dead_code_reset_max_fraction)
        codebook_size = int(self.hparams.codebook_size)
        max_reset = max(1, int(codebook_size * max_fraction))
        reset_quantizers = self._quantizers_to_reset()
        n_reset = 0
        reset_stats = {}

        with torch.no_grad():
            for quantizer_idx, layer in enumerate(layers):
                if quantizer_idx not in reset_quantizers:
                    continue

                dead = torch.nonzero(
                    self._dead_code_usage[quantizer_idx] <= min_count,
                    as_tuple=False,
                ).flatten()
                dead_before_reset = int(dead.numel())
                reset_stats[quantizer_idx] = {
                    "dead_before_reset": dead_before_reset,
                    "codes_reset": 0,
                }
                if dead.numel() == 0:
                    continue
                if dead.numel() > max_reset:
                    dead = dead[torch.randperm(dead.numel(), device=dead.device)[:max_reset]]

                replacement_idx = torch.randint(
                    0,
                    len(sample),
                    (dead.numel(),),
                    device=sample.device,
                )
                replacements = sample[replacement_idx]
                touched = self._reset_layer_codes(layer, dead.to(sample.device), replacements)
                if touched > 0:
                    codes_reset = int(dead.numel())
                    n_reset += codes_reset
                    reset_stats[quantizer_idx]["codes_reset"] = codes_reset
                else:
                    log.warning(
                        "Dead-code reset found no writable codebook tensor for quantizer %s",
                        quantizer_idx,
                    )

        self._dead_code_usage.zero_()
        self._dead_code_reset_sample = None
        return n_reset, reset_stats

    def _quantize(
        self, z_e: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Replace each latent vector by its nearest codes, for real objects only.

        Why this is needed
        ------------------
        Events have different numbers of objects, but a batch must be rectangular. So each
        event is filled up with empty slots ("padding"), and `mask` says which slots are real:

            event with 2 electrons, 5 slots:   [e1, e2, 0, 0, 0]
            mask:                              [ T,  T, F, F, F]

        During training, the quantizer library does two things with everything it is given:
            1. it moves the codebook entries towards the vectors it sees (a running average);
            2. it averages the commitment loss over all vectors.
        It does not know about the mask. If it saw the padding too, then (1) one codebook entry
        would mostly describe empty slots, and (2) the loss would be too small, because the
        empty slots add almost nothing to the sum but are still counted in the average.

        So we take out the real objects, quantize only those, and put the results back.

        Shapes: B = events in the batch, N = slots per event, D = latent size,
                Q = number of quantizers, n_valid = number of real objects in the batch.

        Args:
            z_e: Encoder output, shape [B, N, D].
            mask: True for real objects, shape [B, N].

        Returns:
            z_q: Quantized vectors, shape [B, N, D]. Zero in empty slots.
            indices: Chosen codes, shape [Q, B, N]. Zero in empty slots; encode() then
                changes those to -1.
            commit_loss: Commitment loss, one value per quantizer.
        """
        valid = mask.bool()

        # Use the simple path when there is nothing to remove (no padding at all), when there
        # is nothing to keep (only padding), or when the encoder gives one vector per event,
        # so that the mask does not describe its output.
        if valid.shape != z_e.shape[:-1] or valid.all() or not valid.any():
            return self.vector_quantization(z_e)

        # z_e[valid] picks out the real objects: [B, N, D] -> [n_valid, D].
        z_q_valid, indices_valid, commit_loss = self.vector_quantization(z_e[valid])

        # Put the quantized vectors back in their slots. new_zeros makes an array of zeros
        # with the same data type and on the same device (CPU or GPU).
        z_q = z_q_valid.new_zeros(z_e.shape)
        z_q[valid] = z_q_valid

        # The same for the codes. Here the quantizer axis Q comes first.
        indices = indices_valid.new_zeros((len(indices_valid), *valid.shape))
        indices[:, valid] = indices_valid

        return z_q, indices, commit_loss

    def encode(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode input data to quantized embeddings.

        Args:
            batch: Dictionary containing 'csts' tensor of shape [batch_size, n_csts, d_vector]
                and 'mask' tensor of shape [batch_size, n_csts]

        Returns:
            z_q: Quantized embeddings of shape [n_valid, codebook_dim]
            indices: Indices of shape [n_valid, num_quantizers]
            commit_loss: Commitment loss tensor
        """

        # Encode
        z_e = self.encoder(batch)  # [batch_size, n_csts, codebook_dim]

        # Quantize
        z_q, indices_batched, commit_loss = self._quantize(z_e, batch["mask"])

        # Move dimensions [n_codes, batch_dim, n_csts] -> [batch_dim, n_csts, n_codes]
        indices = indices_batched.permute(1, 2, 0).contiguous()
        # Set masked positions to -1
        indices = indices.masked_fill(~batch["mask"].unsqueeze(-1), -1)

        return z_q, indices, commit_loss.mean()

    def encode_with_encoder_output(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_e = self.encoder(batch)
        z_q, indices_batched, commit_loss = self._quantize(z_e, batch["mask"])
        indices = indices_batched.permute(1, 2, 0).contiguous()
        indices = indices.masked_fill(~batch["mask"].unsqueeze(-1), -1)
        return z_q, indices, commit_loss.mean(), z_e

    def decode(self, z_q: torch.Tensor, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode quantized embeddings.

        Args:
            z_q: Quantized embeddings [n_valid, codebook_dim]
            batch: Original batch dict with 'csts' and 'mask'

        Returns:
            reconstructed_csts
        """
        # Decode
        x_hat_valid = self.decoder(z_q, batch)  # [n_valid, d_vector]
        return x_hat_valid

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict cluster labels for input data.

        Args:
            batch: Dictionary containing 'csts' and 'mask'

        Returns:
            Indices of shape [batch_size, n_csts, num_quantizers]
            Masked positions will have index -1
        """
        return self.encode(batch)[1]

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step with reconstruction and commitment loss.

        Args:
            batch: Dictionary containing data tensors
            batch_idx: Index of current batch

        Returns:
            Total loss tensor
        """
        # Encode
        z_q, indices, commit_loss, z_e = self.encode_with_encoder_output(batch)
        self._collect_data_codebook_init_samples(z_e, batch)
        self._track_dead_code_usage(z_e, indices, batch)

        # Compute reconstruction loss
        recon_loss, reconstruction = self._reconstruction_loss_and_prediction(z_q, batch)

        # Total loss
        total_loss = self.reconstruction_weight * recon_loss + commit_loss

        # Log metrics
        self.log("train/total_loss", total_loss, prog_bar=True)
        self.log("train/recon_loss", recon_loss, prog_bar=True)
        self.log("train/commit_loss", commit_loss, prog_bar=True)

        self._log_feature_reconstruction("train", reconstruction, batch)
        self._log_codebook_usage("train", indices)

        return total_loss

    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        initialized = self._initialize_codebooks_from_data()
        if initialized > 0:
            self.log(
                "train/codebook/data_initialized_codes",
                float(initialized),
                on_step=True,
                on_epoch=False,
            )

        if not self.hparams.dead_code_reset:
            return
        interval = int(self.hparams.dead_code_reset_interval)
        if interval <= 0 or self.global_step == 0 or self.global_step % interval != 0:
            return

        n_reset, reset_stats = self._reset_dead_codes()
        self.log("train/codebook/dead_codes_reset", float(n_reset), on_step=True, on_epoch=False)
        codebook_size = int(self.hparams.codebook_size)
        for quantizer_idx, stats in reset_stats.items():
            dead_before_reset = stats["dead_before_reset"]
            self.log(
                f"train/codebook/q{quantizer_idx}_dead_before_reset",
                float(dead_before_reset),
                on_step=True,
                on_epoch=False,
            )
            self.log(
                f"train/codebook/q{quantizer_idx}_dead_fraction_before_reset",
                dead_before_reset / codebook_size,
                on_step=True,
                on_epoch=False,
            )
            self.log(
                f"train/codebook/q{quantizer_idx}_codes_reset",
                float(stats["codes_reset"]),
                on_step=True,
                on_epoch=False,
            )
        if n_reset > 0:
            log.info("Reset %s dead codebook entries at step %s", n_reset, self.global_step)

    def validation_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int
    ) -> Dict[str, torch.Tensor]:
        """Validation step."""
        # Encode
        z_q, indices, commit_loss = self.encode(batch)

        # Compute reconstruction loss
        recon_loss, reconstruction = self._reconstruction_loss_and_prediction(z_q, batch)

        # Total loss
        total_loss = self.reconstruction_weight * recon_loss + commit_loss

        # Log metrics
        self.log("val/total_loss", total_loss, prog_bar=True)
        self.log("val/recon_loss", recon_loss, prog_bar=True)
        self.log("val/commit_loss", commit_loss, prog_bar=True)
        self._log_feature_reconstruction("val", reconstruction, batch)
        self._log_codebook_usage("val", indices)

        return {"val_loss": total_loss, "indices": indices}

    def predict_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Predict step returns indices."""
        return self(batch)
