"""
Model wrappers for ASR models.

Responsible only for inference. No evaluation or benchmarking logic lives
here -- transcribe() returns a TranscriptionResult(text, latency) and
nothing else.
"""

__author__ = "Anand Tharad"

import logging
import tempfile
import os
import time
from dataclasses import dataclass
from typing import Union
import torch
import numpy as np
import soundfile as sf
from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel, ASRModel

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    latency: float


class ModelWrapper:
    """Wrapper class to handle different model types uniformly."""

    SUPPORTED_TYPES = ("hybrid_rnnt", "indic_conformer")

    def __init__(self, model_path: str, model_type: str = "hybrid_rnnt", language_id: str = "hi"):
        if model_type not in self.SUPPORTED_TYPES:
            raise ValueError(
                f"Unknown model type: {model_type}. Supported: {self.SUPPORTED_TYPES}"
            )
        self.model_path = model_path
        self.model_type = model_type
        self.language_id = language_id
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._loaded = False

    def load_model(self):
        """Load the appropriate model based on type."""
        logger.info(f"Loading {self.model_type} model from: {self.model_path}")

        if self.model_type == "hybrid_rnnt":
            self.model = EncDecHybridRNNTCTCBPEModel.restore_from(self.model_path)
        elif self.model_type == "indic_conformer":
            self.model = ASRModel.restore_from(
                restore_path=self.model_path,
                map_location=self.device
            )
        else:
            # Unreachable due to the check in __init__, kept for safety.
            raise ValueError(f"Unknown model type: {self.model_type}")

        self.model = self.model.to(self.device).eval()
        self._loaded = True
        logger.info(f"Model loaded on {self.device}")
        return self.model

    def transcribe(self, audio_input) -> TranscriptionResult:
        """Transcribe audio using the appropriate model."""
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if self.model_type == "hybrid_rnnt":
            return self._transcribe_hybrid_rnnt(audio_input)
        elif self.model_type == "indic_conformer":
            return self._transcribe_indic_conformer(audio_input)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _prepare_audio_for_saving(self, audio: np.ndarray) -> np.ndarray:
        """Prepare audio array for saving with soundfile: mono, float32, peak-normalized."""
        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().numpy()
        if audio.ndim == 2:
            # Collapse to mono by taking the first channel.
            audio = audio.squeeze(0) if audio.shape[0] == 1 else audio[0]
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        peak = np.abs(audio).max() if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak
        return audio

    def _sync_cuda(self) -> None:
        """Synchronize CUDA so latency measurements aren't skewed by async kernels."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _transcribe_hybrid_rnnt(self, audio: Union[np.ndarray, torch.Tensor]) -> TranscriptionResult:
        """Transcribe using Hybrid RNNT model."""
        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().numpy()
        if audio.ndim == 2:
            audio = audio.squeeze(0) if audio.shape[0] == 1 else audio[0]
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Ensure any prior async CUDA work is done before starting the clock.
        self._sync_cuda()
        start = time.perf_counter()

        with torch.inference_mode():
            hypotheses = self.model.transcribe([audio], return_hypotheses=True)

        self._sync_cuda()
        end = time.perf_counter()

        if hasattr(hypotheses[0], 'text'):
            text = hypotheses[0].text
        else:
            text = str(hypotheses[0])

        return TranscriptionResult(text=text.strip(), latency=end - start)

    def _transcribe_indic_conformer(self, audio: Union[np.ndarray, torch.Tensor]) -> TranscriptionResult:
        """Transcribe using IndicConformer model."""
        audio_path = None

        try:
            audio = self._prepare_audio_for_saving(audio)

            fd, audio_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)  # sf.write opens its own handle on the path
            sf.write(audio_path, audio, 16000)

            self._sync_cuda()
            start = time.perf_counter()

            with torch.no_grad():
                transcriptions = self.model.transcribe(
                    audio=[audio_path],
                    batch_size=1,
                    language_id=self.language_id,
                    verbose=False
                )

            self._sync_cuda()
            end = time.perf_counter()

            result = transcriptions[0]
            if isinstance(result, (list, tuple)):
                result = result[0]
            if hasattr(result, "text"):
                result = result.text

            return TranscriptionResult(text=str(result).strip(), latency=end - start)

        finally:
            if audio_path and os.path.exists(audio_path):
                try:
                    os.unlink(audio_path)
                except OSError as e:
                    logger.warning(f"Failed to remove temp audio file {audio_path}: {e}")
