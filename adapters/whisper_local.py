"""Whisper encoder adapter (frozen, eval, no gradients, audio representations only).

Loads the LOCAL checkpoint at configs/paths.yaml -> models.whisper.local_path.
The decoder is never run: no transcription, no pretrained emotion head, no text.
Official-compatible behaviour is preserved:
  * fixed 30 s encoder window (1500 output positions) and the official mel front-end,
  * no truncation of the positional embedding and no silent shortening of long audio,
  * long audio is processed as non-overlapping 30 s windows, tail window right-padded.

Recorded limitation: the released Whisper encoder has no true length attention mask, so
pooling that excludes padding positions does NOT mean those positions had no influence on
the retained representations. This limitation is reported with every cache entry.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


class WhisperLocalAdapter:
    name = "whisper"

    def __init__(self, local_path: str, device: str = "mps", dtype: str | None = None,
                 layer: str = "last"):
        import torch
        from transformers import WhisperFeatureExtractor, WhisperModel

        self.torch = torch
        self.path = str(local_path)
        self.device = device
        self.layer = layer
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(self.path)
        default_dtype = torch.float16 if device == "mps" else torch.float32
        self.dtype = getattr(torch, dtype) if dtype else default_dtype
        self.model = WhisperModel.from_pretrained(self.path, dtype=self.dtype)
        self.model = self.model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.encoder = self.model.encoder
        cfg = self.model.config
        self.sr = 16000
        self.max_samples = self.feature_extractor.n_samples          # 480000 (30 s)
        self.hop_output = 0.02                                        # 1500 positions / 30 s
        self.max_positions = cfg.max_source_positions                 # 1500
        self.d_model = cfg.d_model                                    # 1280
        self.n_mels = cfg.num_mel_bins                                # 128
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.encoder_param_count = sum(p.numel() for p in self.encoder.parameters())
        self.fingerprint = self._fingerprint()

    def _fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(b"whisper-local-v1")
        h.update(str(self.path).encode())
        for f in ["config.json", "preprocessor_config.json"]:
            p = Path(self.path) / f
            if p.exists():
                h.update(p.read_bytes())
        h.update(str(self.max_positions).encode())
        h.update(self.layer.encode())
        h.update(str(self.dtype).encode())
        return h.hexdigest()[:32]

    def n_windows(self, n_samples: int) -> int:
        return max(1, math.ceil(n_samples / self.max_samples))

    def _mel_batch(self, waves: list[np.ndarray]) -> "object":
        feats = self.feature_extractor(
            waves, sampling_rate=self.sr, return_tensors="pt",
            padding="max_length", truncation=False, return_attention_mask=False)
        return feats.input_features.to(self.device, dtype=self.dtype)

    def encode_wave(self, wave: np.ndarray) -> dict:
        """Encode one utterance (any length) and return frames plus validity bookkeeping."""
        torch = self.torch
        n = len(wave)
        n_win = self.n_windows(n)
        chunks = [wave[i * self.max_samples:(i + 1) * self.max_samples] for i in range(n_win)]
        feats = self._mel_batch(chunks)
        with torch.no_grad():
            out = self.encoder(feats)
        hs = out.last_hidden_state                      # [n_win, 1500, 1280]
        hs = hs.to(torch.float32).cpu().numpy()
        frames = hs.reshape(n_win * self.max_positions, self.d_model)
        times = (np.arange(n_win * self.max_positions) + 0.5) * self.hop_output
        valid = times < (n / self.sr)
        return {"features": frames, "valid_mask": valid, "frame_times_s": times,
                "actual_audio_samples": n, "checkpoint_fingerprint": self.fingerprint,
                "n_windows": n_win}

    def encode(self, wave: np.ndarray) -> dict:
        """Pooled representation: valid-frame mean and std concatenated (2*d_model)."""
        r = self.encode_wave(wave)
        f, v = r["features"], r["valid_mask"]
        if not v.any():
            v = np.ones_like(v, dtype=bool)
        fv = f[v]
        pooled = np.concatenate([fv.mean(axis=0), fv.std(axis=0)])
        return {"pooled": pooled.astype(np.float32), "n_valid_frames": int(v.sum()),
                "n_frames": int(len(v)), "frame_times_s": r["frame_times_s"],
                "valid_mask": v, "actual_audio_samples": r["actual_audio_samples"],
                "checkpoint_fingerprint": self.fingerprint, "n_windows": r["n_windows"]}

    def provenance(self) -> dict:
        cfg = json.loads((Path(self.path) / "config.json").read_text())
        return {"family": "whisper", "architectures": cfg.get("architectures"),
                "variant": "_name_or_path=" + str(cfg.get("_name_or_path")),
                "d_model": self.d_model, "n_mels": self.n_mels,
                "encoder_layers": cfg.get("encoder_layers"),
                "max_source_positions": self.max_positions,
                "params_total": self.param_count, "params_encoder": self.encoder_param_count,
                "dtype_used": str(self.dtype), "device": self.device,
                "decoder_run": False, "fingerprint": self.fingerprint}
