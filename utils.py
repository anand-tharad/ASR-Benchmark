"""
Utility functions for the ASR benchmark package.
"""

__author__ = "Anand Tharad"

import logging
import time
from contextlib import contextmanager
from typing import Generator, Optional
import torch
import numpy as np


logger = logging.getLogger(__name__)


@contextmanager
def timer(name: str = "operation") -> Generator[float, None, None]:
    """
    Context manager for timing operations.

    Args:
        name: Name of the operation for logging

    Yields:
        Start time in seconds
    """
    start = time.perf_counter()
    logger.debug(f"Starting {name}")
    try:
        yield start
    finally:
        elapsed = time.perf_counter() - start
        logger.debug(f"{name} completed in {elapsed:.3f}s")


@contextmanager
def gpu_memory_tracker(device: Optional[str] = "cuda") -> Generator[None, None, None]:
    """
    Context manager to track GPU memory usage.

    Args:
        device: Device to track (default: cuda)

    Yields:
        None
    """
    if device != "cuda" or not torch.cuda.is_available():
        yield
        return

    # Reset memory stats at start
    torch.cuda.reset_peak_memory_stats()

    try:
        yield
    finally:
        # Log memory usage
        allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        logger.debug(f"GPU Memory - Allocated: {allocated:.2f} MB, Reserved: {reserved:.2f} MB")


def get_device(device: str = "cuda") -> torch.device:
    """
    Get torch device from string.

    Args:
        device: Device string ('cuda' or 'cpu')

    Returns:
        torch.device object
    """
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        return torch.device("cpu")

    return torch.device(device)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """
    Normalize audio to [-1, 1] range.

    Args:
        audio: Audio waveform as numpy array

    Returns:
        Normalized audio
    """
    if audio.size == 0:
        return audio

    # Avoid division by zero
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    return audio


def ensure_tensor_audio(audio) -> torch.Tensor:
    """
    Ensure audio is a torch tensor with correct shape.

    Args:
        audio: Audio as numpy array or torch tensor

    Returns:
        Audio as torch tensor with shape (1, T)
    """
    if isinstance(audio, np.ndarray):
        audio_tensor = torch.from_numpy(audio).float()
    elif isinstance(audio, torch.Tensor):
        audio_tensor = audio.float()
    else:
        raise ValueError(f"Unsupported audio type: {type(audio)}")

    # Ensure correct shape
    if audio_tensor.ndim == 1:
        audio_tensor = audio_tensor.unsqueeze(0)
    elif audio_tensor.ndim == 2 and audio_tensor.shape[0] > 1:
        # Multiple channels - take first channel
        audio_tensor = audio_tensor[0:1, :]
    elif audio_tensor.ndim == 2:
        # Already (1, T)
        pass
    else:
        raise ValueError(f"Unexpected audio shape: {audio_tensor.shape}")

    return audio_tensor


def compute_rtf(latency: float, duration: float) -> float:
    """
    Compute Real Time Factor.

    Args:
        latency: Processing time in seconds
        duration: Audio duration in seconds

    Returns:
        RTF value
    """
    return latency / duration if duration > 0 else 0.0


def compute_throughput(duration: float, latency: float) -> float:
    """
    Compute throughput (audio duration per second of processing time).

    Args:
        duration: Audio duration in seconds
        latency: Processing time in seconds

    Returns:
        Throughput value
    """
    return duration / latency if latency > 0 else 0.0


def human_readable_time(seconds: float) -> str:
    """
    Convert seconds to human-readable time format.

    Args:
        seconds: Time in seconds

    Returns:
        Human-readable time string
    """
    if seconds < 1:
        return f"{seconds * 1000:.1f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"


def validate_cuts_file(cuts_path: str) -> bool:
    """
    Validate that a cuts file exists and is readable.

    Args:
        cuts_path: Path to cuts file

    Returns:
        True if valid, False otherwise
    """
    from pathlib import Path

    path = Path(cuts_path)
    if not path.exists():
        logger.error(f"Cuts file not found: {cuts_path}")
        return False

    if not path.is_file():
        logger.error(f"Cuts path is not a file: {cuts_path}")
        return False

    # Check file size
    file_size = path.stat().st_size
    if file_size == 0:
        logger.error(f"Cuts file is empty: {cuts_path}")
        return False

    return True


def ensure_directory(path: str) -> None:
    """
    Ensure a directory exists, creating it if necessary.

    Args:
        path: Directory path
    """
    from pathlib import Path

    Path(path).mkdir(parents=True, exist_ok=True)
    logger.debug(f"Ensured directory exists: {path}")
