"""
Report generation for ASR benchmark results.

Generates CSV, JSON, and TXT alignment reports from benchmark data.
"""

__author__ = "Anand Tharad"

import json
import csv
from pathlib import Path
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Generate reports from benchmark results.

    Writes CSV, JSON, and alignment text files. This module contains no
    evaluation logic of its own -- it only formats data produced by
    evaluator.py (in particular, the real DP alignment/traceback for the
    Kaldi-style alignment file, rather than re-deriving an approximate
    operation sequence from correct/sub/del/ins counts).
    """

    def __init__(self):
        """Initialize the report generator."""
        pass

    def write_results_csv(
        self,
        results: List[Any],
        output_path: Path
    ) -> None:
        """
        Write per-utterance results to CSV.

        Args:
            results: List of UtteranceBenchmarkResult objects
            output_path: Path to output CSV file
        """
        logger.info(f"Writing results CSV to {output_path}")

        if not results:
            logger.warning("No results to write")
            return

        # Define CSV columns
        fieldnames = [
            'cut_id',
            'duration',
            'latency',
            'rtf',
            'throughput',
            'reference',
            'hypothesis',
            'correct',
            'substitutions',
            'deletions',
            'insertions',
            'errors',
            'num_words',
            'accuracy',
            'wer'
        ]

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for result in results:
                row = {
                    'cut_id': result.cut_id,
                    'duration': f"{result.duration:.3f}",
                    'latency': f"{result.latency:.3f}",
                    'rtf': f"{result.rtf:.3f}",
                    'throughput': f"{result.throughput:.3f}",
                    'reference': result.ref,
                    'hypothesis': result.hyp,
                    'correct': result.correct,
                    'substitutions': result.substitutions,
                    'deletions': result.deletions,
                    'insertions': result.insertions,
                    'errors': result.errors,
                    'num_words': result.num_words,
                    'accuracy': f"{result.accuracy:.2f}",
                    'wer': f"{result.wer:.2f}"
                }
                writer.writerow(row)

        logger.info(f"Results CSV written: {len(results)} rows")

    def write_alignment_txt(
        self,
        results: List[Any],
        output_path: Path
    ) -> None:
        """
        Write Kaldi-style alignment text file.

        Uses the actual DP traceback (result.alignment) produced by
        evaluator.py, so REF/HYP/OPS lines are token-aligned and the
        operation sequence is the real one -- not an approximation
        reconstructed from the C/S/D/I counts.

        Args:
            results: List of UtteranceBenchmarkResult objects
            output_path: Path to output alignment file
        """
        logger.info(f"Writing alignment text to {output_path}")

        if not results:
            logger.warning("No results to write alignment")
            return

        with open(output_path, 'w', encoding='utf-8') as f:
            for idx, result in enumerate(results):
                # Write utterance header
                f.write(f"{result.cut_id}\n")

                alignment = result.alignment
                if alignment is not None:
                    # Real, token-aligned REF/HYP lines from the DP traceback
                    ref_line = ' '.join(alignment.aligned_ref)
                    hyp_line = ' '.join(alignment.aligned_hyp)
                    ops_line = ' '.join(alignment.operations)
                else:
                    # Fallback if alignment wasn't attached for some reason
                    ref_line = result.ref
                    hyp_line = result.hyp
                    ops_line = ''

                f.write(f"REF : {ref_line}\n")
                f.write(f"HYP : {hyp_line}\n")
                f.write(f"OPS : {ops_line}\n")

                # Write statistics
                f.write(f"Corr : {result.correct}\n")
                f.write(f"Sub : {result.substitutions}\n")
                f.write(f"Del : {result.deletions}\n")
                f.write(f"Ins : {result.insertions}\n")
                f.write(f"WER : {result.wer:.2f}\n")
                f.write(f"ACC : {result.accuracy:.2f}\n")

                # Add blank line between utterances
                if idx < len(results) - 1:
                    f.write("\n")

        logger.info(f"Alignment text written: {len(results)} utterances")

    def generate_summary(
        self,
        results: List[Any],
        corpus_result: Any,
        total_duration: float,
        total_latency: float,
        peak_memory_mb: float
    ) -> Dict[str, Any]:
        """
        Generate summary dictionary from benchmark results.

        Args:
            results: List of UtteranceBenchmarkResult objects
            corpus_result: CorpusResult object (must expose
                total_reference_words, correct, substitutions, deletions,
                insertions, errors, accuracy, wer)
            total_duration: Total audio duration in seconds
            total_latency: Total processing time in seconds
            peak_memory_mb: Peak GPU memory in MB

        Returns:
            Dictionary with summary metrics
        """
        # Compute additional metrics
        avg_latency = total_latency / len(results) if results else 0.0
        rtf = total_latency / total_duration if total_duration > 0 else 0.0

        # Compute median latency
        latencies = sorted([r.latency for r in results]) if results else []
        median_latency = latencies[len(latencies) // 2] if latencies else 0.0

        # Compute P95 latency
        if latencies:
            p95_idx = int(len(latencies) * 0.95)
            p95_latency = latencies[p95_idx] if p95_idx < len(latencies) else latencies[-1]
        else:
            p95_latency = 0.0

        # Build summary
        summary = {
            "Metric": [],
            "Value": []
        }

        # Add all metrics
        summary["Metric"].append("Utterances")
        summary["Value"].append(str(len(results)))

        if corpus_result:
            summary["Metric"].append("Reference Words")
            summary["Value"].append(str(corpus_result.total_reference_words))

            summary["Metric"].append("Correct")
            summary["Value"].append(str(corpus_result.correct))

            summary["Metric"].append("Substitutions")
            summary["Value"].append(str(corpus_result.substitutions))

            summary["Metric"].append("Deletions")
            summary["Value"].append(str(corpus_result.deletions))

            summary["Metric"].append("Insertions")
            summary["Value"].append(str(corpus_result.insertions))

            summary["Metric"].append("Errors")
            summary["Value"].append(str(corpus_result.errors))

            summary["Metric"].append("Accuracy")
            summary["Value"].append(f"{corpus_result.accuracy:.2f}")

            summary["Metric"].append("WER")
            summary["Value"].append(f"{corpus_result.wer:.2f}")

        summary["Metric"].append("Average Latency")
        summary["Value"].append(f"{avg_latency:.3f}")

        summary["Metric"].append("Median Latency")
        summary["Value"].append(f"{median_latency:.3f}")

        summary["Metric"].append("P95 Latency")
        summary["Value"].append(f"{p95_latency:.3f}")

        summary["Metric"].append("RTF")
        summary["Value"].append(f"{rtf:.3f}")

        summary["Metric"].append("Peak GPU Memory (MB)")
        summary["Value"].append(f"{peak_memory_mb:.2f}")

        return summary

    def write_summary_csv(
        self,
        summary: Dict[str, Any],
        output_path: Path
    ) -> None:
        """
        Write summary to CSV file.

        Args:
            summary: Summary dictionary
            output_path: Path to output CSV file
        """
        logger.info(f"Writing summary CSV to {output_path}")

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Metric", "Value"])

            for metric, value in zip(summary["Metric"], summary["Value"]):
                writer.writerow([metric, value])

        logger.info("Summary CSV written")

    def write_summary_json(
        self,
        summary: Dict[str, Any],
        output_path: Path
    ) -> None:
        """
        Write summary to JSON file.

        Args:
            summary: Summary dictionary
            output_path: Path to output JSON file
        """
        logger.info(f"Writing summary JSON to {output_path}")

        # Convert to a proper JSON dictionary
        json_data = {}
        for metric, value in zip(summary["Metric"], summary["Value"]):
            json_data[metric] = value

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2)

        logger.info("Summary JSON written")
