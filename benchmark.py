"""
Main entry point for ASR benchmarking.

Orchestrates loading data, loading models, running inference,
computing metrics, and generating reports.

This module is orchestration-only: no DP/alignment logic (evaluator.py)
and no report writing (reports.py) live here.
"""

__author__ = "Anand Tharad"

import argparse
import logging
import time
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass
import sys

import torch
from lhotse.cut import CutSet, Cut

from models import ModelWrapper, TranscriptionResult
from evaluator import Evaluator, CorpusResult, UtteranceResult
from reports import ReportGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration for a single benchmark run."""
    model_path: Path
    model_type: str
    cuts_path: Path
    output_dir: Path
    batch_size: int = 1
    warmup_steps: int = 5
    device: str = "cuda"
    max_cuts: Optional[int] = None
    language_id: str = "hi"
    dtype: str = "float32"


@dataclass
class UtteranceBenchmarkResult:
    """
    Per-utterance benchmark result.

    Composes timing/throughput fields (owned by the benchmark runner) with
    the evaluator's own UtteranceResult (owned by evaluator.py), instead of
    flattening evaluator fields into a duplicate set of attributes that then
    have to be re-assembled into a new UtteranceResult later. The property
    accessors below preserve the previous flat attribute API
    (result.ref, result.correct, result.wer, ...) so existing callers
    (e.g. reports.py) do not need to change.
    """
    cut_id: str
    duration: float
    latency: float
    rtf: float
    throughput: float
    utt_result: UtteranceResult

    @property
    def ref(self) -> str:
        return self.utt_result.reference

    @property
    def hyp(self) -> str:
        return self.utt_result.hypothesis

    @property
    def correct(self) -> int:
        return self.utt_result.correct

    @property
    def substitutions(self) -> int:
        return self.utt_result.substitutions

    @property
    def deletions(self) -> int:
        return self.utt_result.deletions

    @property
    def insertions(self) -> int:
        return self.utt_result.insertions

    @property
    def errors(self) -> int:
        return self.utt_result.errors

    @property
    def num_words(self) -> int:
        return self.utt_result.num_words

    @property
    def accuracy(self) -> float:
        return self.utt_result.accuracy

    @property
    def wer(self) -> float:
        return self.utt_result.wer

    @property
    def alignment(self):
        return self.utt_result.alignment


class BenchmarkRunner:
    """
    Main orchestrator for running benchmarks.

    Loads cuts, loads model, runs inference, computes metrics,
    and generates reports.
    """

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.model: Optional[ModelWrapper] = None
        self.cuts: Optional[CutSet] = None
        self.evaluator = Evaluator()
        self.report_generator = ReportGenerator()

        # Runtime data
        self.cut_results: List[UtteranceBenchmarkResult] = []
        self.corpus_result: Optional[CorpusResult] = None
        self.total_latency: float = 0.0
        self.total_audio_duration: float = 0.0
        self.peak_memory_mb: float = 0.0

    def load_data(self) -> None:
        """Load CutSet from the provided cuts file."""
        logger.info(f"Loading cuts from {self.config.cuts_path}")

        if not self.config.cuts_path.exists():
            raise FileNotFoundError(f"Cuts file not found: {self.config.cuts_path}")

        self.cuts = CutSet.from_jsonl(self.config.cuts_path)

        if self.config.max_cuts:
            self.cuts = self.cuts[:self.config.max_cuts]

        logger.info(f"Loaded {len(self.cuts)} cuts")

    def load_model(self) -> None:
        """Load model using the wrapper."""
        logger.info(f"Loading model from {self.config.model_path}")
        logger.info(f"Model type: {self.config.model_type}")

        if not self.config.model_path.exists():
            raise FileNotFoundError(f"Model path not found: {self.config.model_path}")

        self.model = ModelWrapper(
            str(self.config.model_path),
            self.config.model_type,
            self.config.language_id,
            device=str(self.device),
            dtype=self.config.dtype
        )
        self.model.load_model()
        logger.info("Model loaded successfully")

    def warmup(self) -> None:
        """Run warmup inferences to initialize CUDA and model."""
        if self.cuts is None or len(self.cuts) == 0:
            logger.warning("No cuts available for warmup")
            return

        logger.info(f"Running {self.config.warmup_steps} warmup steps")

        # Take first N cuts for warmup
        warmup_cuts = self.cuts[:min(self.config.warmup_steps, len(self.cuts))]

        for i, cut in enumerate(warmup_cuts):
            try:
                # Load audio and transcribe
                audio = cut.load_audio()
                _ = self.model.transcribe(audio)
                logger.debug(f"Warmup step {i + 1}/{len(warmup_cuts)} complete")
            except Exception as e:
                logger.warning(f"Warmup step {i + 1} failed: {e}")
                continue

        # Reset CUDA memory stats after warmup
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        logger.info("Warmup complete")

    def run_benchmark(self) -> None:
        """Run the full benchmark on all cuts."""
        logger.info(f"Starting benchmark on {len(self.cuts)} utterances")

        total_start = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        num_cuts = len(self.cuts)
        for idx, cut in enumerate(self.cuts):
            try:
                result = self._benchmark_utterance(cut)
                self.cut_results.append(result)

                # Update totals
                self.total_audio_duration += result.duration
                self.total_latency += result.latency

                if (idx + 1) % 10 == 0:
                    logger.info(f"Processed {idx + 1}/{num_cuts} utterances")

            except Exception as e:
                logger.error(f"Failed to process cut {cut.id}: {e}")
                continue

        # Get peak memory after all inference
        if torch.cuda.is_available():
            self.peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        total_time = time.perf_counter() - total_start
        logger.info(f"Benchmark complete in {total_time:.2f}s")
        logger.info(f"Processed {len(self.cut_results)}/{num_cuts} utterances")

    def _benchmark_utterance(self, cut: Cut) -> UtteranceBenchmarkResult:
        """
        Run benchmark on a single utterance.

        Args:
            cut: Lhotse Cut object containing audio and reference text

        Returns:
            UtteranceBenchmarkResult for this utterance
        """
        # Load audio
        audio = cut.load_audio()
        duration = cut.duration

        # Run transcription with timing
        start_time = time.perf_counter()
        trans_result = self.model.transcribe(audio)
        end_time = time.perf_counter()

        latency = end_time - start_time
        rtf = latency / duration if duration > 0 else 0.0
        throughput = duration / latency if latency > 0 else 0.0

        # Get reference text
        ref_text = cut.supervisions[0].text if cut.supervisions else ""

        # Compute metrics (evaluator owns all evaluation logic, including
        # the alignment we need later for the Kaldi-style report)
        utt_result = self.evaluator.evaluate_utterance(ref_text, trans_result.text)

        # Build result -- the evaluator's UtteranceResult is kept as-is,
        # not flattened/duplicated.
        return UtteranceBenchmarkResult(
            cut_id=cut.id,
            duration=duration,
            latency=latency,
            rtf=rtf,
            throughput=throughput,
            utt_result=utt_result
        )

    def compute_corpus_metrics(self) -> None:
        """Compute corpus-level metrics."""
        if not self.cut_results:
            logger.warning("No results to compute corpus metrics")
            return

        # Reuse the UtteranceResult objects directly -- no reconstruction
        utt_results = [r.utt_result for r in self.cut_results]
        self.corpus_result = self.evaluator.evaluate_corpus(utt_results)

        logger.info(f"Corpus WER: {self.corpus_result.wer:.2f}%")
        logger.info(f"Corpus Accuracy: {self.corpus_result.accuracy:.2f}%")

    def generate_reports(self) -> None:
        """Generate all output reports."""
        logger.info(f"Generating reports in {self.config.output_dir}")

        # Create output directory
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        # Generate CSV
        self.report_generator.write_results_csv(
            self.cut_results,
            self.config.output_dir / "results.csv"
        )

        # Generate summary
        summary = self.report_generator.generate_summary(
            self.cut_results,
            self.corpus_result,
            self.total_audio_duration,
            self.total_latency,
            self.peak_memory_mb
        )
        self.report_generator.write_summary_csv(
            summary,
            self.config.output_dir / "summary.csv"
        )
        self.report_generator.write_summary_json(
            summary,
            self.config.output_dir / "summary.json"
        )

        # Generate alignment text file (uses the real DP traceback)
        self.report_generator.write_alignment_txt(
            self.cut_results,
            self.config.output_dir / "alignment.txt"
        )

        logger.info("All reports generated successfully")

    def run(self) -> None:
        """Run the complete benchmarking pipeline."""
        try:
            self.load_data()
            self.load_model()
            self.warmup()
            self.run_benchmark()
            self.compute_corpus_metrics()
            self.generate_reports()

            logger.info("=" * 50)
            logger.info("BENCHMARK COMPLETE")
            logger.info(f"Processed {len(self.cut_results)} utterances")
            if self.corpus_result:
                logger.info(f"Corpus WER: {self.corpus_result.wer:.2f}%")
                logger.info(f"Corpus Accuracy: {self.corpus_result.accuracy:.2f}%")
            logger.info(f"Peak GPU Memory: {self.peak_memory_mb:.2f} MB")
            logger.info("=" * 50)

        except Exception as e:
            logger.error(f"Benchmark failed: {e}")
            raise


def parse_args() -> BenchmarkConfig:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark ASR models for production-quality evaluation"
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        required=True,
        help="Path to the model: a .nemo file for hybrid_rnnt/indic_conformer, "
             "or the model directory for sravaani"
    )
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["hybrid_rnnt", "indic_conformer", "sravaani"],
        help="Type of model to benchmark"
    )
    parser.add_argument(
        "--cuts",
        type=Path,
        required=True,
        help="Path to cuts file (JSONL format)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for results"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for inference (default: 1)"
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=5,
        help="Number of warmup steps (default: 5)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use (default: cuda)"
    )
    parser.add_argument(
        "--max_cuts",
        type=int,
        default=None,
        help="Maximum number of cuts to process (default: all)"
    )
    parser.add_argument(
        "--language_id",
        type=str,
        default="hi",
        help="Language ID for IndicConformer models (default: hi). "
             "Ignored by sravaani, which is multilingual."
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16"],
        help="Compute precision for sravaani (default: float32). SraVaani ships "
             "fp16 graphs but upcasts to fp32 unless float16 is requested; "
             "float16 needs a GPU. Ignored by the NeMo model types."
    )

    args = parser.parse_args()

    return BenchmarkConfig(
        model_path=args.model_path,
        model_type=args.model_type,
        cuts_path=args.cuts,
        output_dir=args.output,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        device=args.device,
        max_cuts=args.max_cuts,
        language_id=args.language_id,
        dtype=args.dtype
    )


def main() -> None:
    """Main entry point."""
    config = parse_args()

    # Validate inputs
    if not config.model_path.exists():
        logger.error(f"Model path not found: {config.model_path}")
        sys.exit(1)

    if not config.cuts_path.exists():
        logger.error(f"Cuts file not found: {config.cuts_path}")
        sys.exit(1)

    try:
        runner = BenchmarkRunner(config)
        runner.run()
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
