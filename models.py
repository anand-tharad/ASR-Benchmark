"""
Model wrappers for ASR models.

Responsible only for inference. No evaluation or benchmarking logic lives
here -- transcribe() returns a TranscriptionResult(text, latency) and
nothing else.

Framework imports are deliberately lazy: NeMo is pulled in only when a NeMo
model type is loaded, and transformers only for SraVaani. This lets a single
environment benchmark SraVaani (which ships TorchScript graphs and needs no
nemo_toolkit) without installing NeMo, and vice versa.
"""

__author__ = "Anand Tharad"

import logging
import tempfile
import os
import time
from dataclasses import dataclass
from typing import Optional, Union
import torch
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    latency: float


class ModelWrapper:
    """Wrapper class to handle different model types uniformly."""

    SUPPORTED_TYPES = ("hybrid_rnnt", "indic_conformer", "sravaani")
    SUPPORTED_DTYPES = ("float32", "float16")

    def __init__(
        self,
        model_path: str,
        model_type: str = "hybrid_rnnt",
        language_id: str = "hi",
        device: Optional[str] = None,
        dtype: str = "float32",
    ):
        if model_type not in self.SUPPORTED_TYPES:
            raise ValueError(
                f"Unknown model type: {model_type}. Supported: {self.SUPPORTED_TYPES}"
            )
        if dtype not in self.SUPPORTED_DTYPES:
            raise ValueError(
                f"Unknown dtype: {dtype}. Supported: {self.SUPPORTED_DTYPES}"
            )
        self.model_path = model_path
        self.model_type = model_type
        self.language_id = language_id
        self.dtype = dtype
        self.model = None
        self.device = self._resolve_device(device)
        self._loaded = False

    @staticmethod
    def _resolve_device(device: Optional[str]) -> str:
        """Resolve the requested device, falling back to CPU when CUDA is absent."""
        if device is None:
            return "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available; falling back to CPU")
            return "cpu"
        return device

    def load_model(self):
        """Load the appropriate model based on type."""
        logger.info(f"Loading {self.model_type} model from: {self.model_path}")

        if self.model_type == "hybrid_rnnt":
            self.model = self._load_hybrid_rnnt()
        elif self.model_type == "indic_conformer":
            self.model = self._load_indic_conformer()
        elif self.model_type == "sravaani":
            self.model = self._load_sravaani()
        else:
            # Unreachable due to the check in __init__, kept for safety.
            raise ValueError(f"Unknown model type: {self.model_type}")

        self.model = self.model.to(self.device).eval()

        if self.model_type == "sravaani":
            self._finalize_sravaani()

        self._loaded = True
        logger.info(f"Model loaded on {self.device}")
        return self.model

    def _load_hybrid_rnnt(self):
        """Load a NeMo Hybrid RNNT-CTC BPE checkpoint."""
        from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

        return EncDecHybridRNNTCTCBPEModel.restore_from(self.model_path)

    def _load_indic_conformer(self):
        """Load an IndicConformer NeMo checkpoint."""
        from nemo.collections.asr.models import ASRModel

        return ASRModel.restore_from(
            restore_path=self.model_path,
            map_location=self.device
        )

    def _load_sravaani(self):
        """Load the SraVaani TDT model (HF remote-code TorchScript bundle)."""
        if not os.path.isdir(self.model_path):
            raise ValueError(
                "SraVaani expects a model directory containing config.json and the "
                f"TorchScript graphs, but got: {self.model_path}"
            )

        from transformers import AutoModel

        return AutoModel.from_pretrained(self.model_path, trust_remote_code=True)

    def _finalize_sravaani(self) -> None:
        """
        Settle precision and force eager graph loading for SraVaani.

        The wrapper loads its TorchScript graphs lazily on first use and decides
        fp16-vs-fp32 from the module dtype at that moment, so both have to be
        pinned down here. Without the eager load the first benchmarked utterance
        would absorb the ~900MB graph load and report a wildly inflated latency.
        """
        if self.dtype == "float16":
            if self.device == "cpu":
                # The model itself refuses fp16 on CPU (no fp16 conv kernel), so
                # say so rather than letting the flag look like it took effect.
                logger.warning(
                    "float16 requested but device is CPU; SraVaani will run in float32"
                )
            else:
                self.model = self.model.half()

        # Loading here (outside inference_mode) also keeps the buffers registered
        # by _ensure_loaded from becoming inference tensors.
        ensure_loaded = getattr(self.model, "_ensure_loaded", None)
        if callable(ensure_loaded):
            logger.info("Loading SraVaani TorchScript graphs")
            ensure_loaded()

    def transcribe(self, audio_input) -> TranscriptionResult:
        """Transcribe audio using the appropriate model."""
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if self.model_type == "hybrid_rnnt":
            return self._transcribe_hybrid_rnnt(audio_input)
        elif self.model_type == "indic_conformer":
            return self._transcribe_indic_conformer(audio_input)
        elif self.model_type == "sravaani":
            return self._transcribe_sravaani(audio_input)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    @staticmethod
    def _to_mono_float32(audio: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Collapse audio to a 1-D float32 mono array.

        Multi-channel input keeps the first channel rather than averaging, so
        every model in a benchmark run is fed identical samples.
        """
        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().numpy()
        audio = np.asarray(audio)
        if audio.ndim == 2:
            audio = audio.squeeze(0) if audio.shape[0] == 1 else audio[0]
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        return audio

    def _prepare_audio_for_saving(self, audio) -> np.ndarray:
        """Mono float32 audio, peak-normalized so it survives a WAV round-trip."""
        audio = self._to_mono_float32(audio)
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
        audio = self._to_mono_float32(audio)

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

    def _transcribe_sravaani(self, audio: Union[np.ndarray, torch.Tensor]) -> TranscriptionResult:
        """
        Transcribe using the SraVaani TDT model.

        SraVaani accepts a raw waveform directly, so unlike IndicConformer this
        needs no temp-WAV round trip -- the measured latency is inference only.
        The model is multilingual, so language_id is not used here.
        """
        audio = self._to_mono_float32(audio)

        self._sync_cuda()
        start = time.perf_counter()

        with torch.inference_mode():
            hypotheses = self.model.transcribe(
                [audio],
                batch_size=1,
                return_hypotheses=True
            )

        self._sync_cuda()
        end = time.perf_counter()

        result = hypotheses[0]
        text = result.text if hasattr(result, "text") else str(result)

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
