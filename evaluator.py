# -*- coding: utf-8 -*-
"""
Dynamic programming alignment and WER computation.

Implements classic Levenshtein DP alignment for computing
recognition metrics including WER and accuracy.

Metric definitions (see README for rationale):

    Errors   = Substitutions + Deletions + Insertions
    WER      = Errors / Reference_Words * 100
    Accuracy = 100 - WER

Corpus-level metrics are computed by accumulating counts across all
utterances first (NOT by averaging per-utterance WER/accuracy), then
applying the same WER/Accuracy formulas to the accumulated totals.

NOTE ON SOURCE ENCODING: this file is intentionally kept pure-ASCII (all
non-ASCII characters below are written as \\uXXXX escapes rather than literal
bytes) so it can't be mangled by an editor, terminal, or `scp`/`git` running
under a non-UTF-8 locale. If you need to re-save this file, keep it ASCII or
explicitly save as UTF-8.
"""

__author__ = "Anand Tharad"

import logging
import string
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import re

logger = logging.getLogger(__name__)

# Characters stripped from the *edges* of a whitespace-split token before
# comparison. Deliberately does NOT touch anything mid-token, since Indic
# scripts attach combining vowel signs / nasalization marks (matras, e.g.
# U+093E DEVANAGARI VOWEL SIGN AA) to the preceding consonant as separate
# Unicode code points with category Mn/Mc. Those categories are NOT matched
# by Python's `\w`, so a naive `re.findall(r'\b\w+\b', text)` tokenizer
# silently splits words apart at every matra and drops the matra entirely
# (e.g. the word "pet" spelled peh + e-matra + tta ends up split into just
# "peh" and "tta", losing the matra). Splitting on whitespace instead and
# trimming only known punctuation from token edges keeps every character of
# the word -- including matras -- intact.
#
# Punctuation set (written as escapes to keep this file pure ASCII):
#   left/right double quotation mark   \u201c \u201d
#   left/right single quotation mark   \u2018 \u2019
#   em dash / en dash                  \u2014 \u2013
#   horizontal ellipsis                \u2026
#   devanagari danda / double danda    \u0964 \u0965
_EDGE_STRIP_CHARS = (
    string.punctuation
    + "\u201c\u201d\u2018\u2019\u2014\u2013\u2026\u0964\u0965"
)


@dataclass
class AlignmentResult:
    """
    Result of DP alignment between reference and hypothesis.

    Attributes:
        aligned_ref: Reference tokens aligned with hypothesis ('*' for insertions)
        aligned_hyp: Hypothesis tokens aligned with reference ('*' for deletions)
        operations: List of operations (C, S, D, I) for each aligned position,
            in reference order (i.e. this is the real traceback, not a
            count-derived approximation).
        correct: Number of correct matches
        substitutions: Number of substitutions
        deletions: Number of deletions
        insertions: Number of insertions
    """
    aligned_ref: List[str]
    aligned_hyp: List[str]
    operations: List[str]
    correct: int
    substitutions: int
    deletions: int
    insertions: int


@dataclass
class UtteranceResult:
    """
    Metrics for a single utterance.

    Attributes:
        correct: Number of correct words
        substitutions: Number of substitutions
        deletions: Number of deletions
        insertions: Number of insertions
        num_words: Number of reference words
        errors: Total errors (substitutions + deletions + insertions)
        accuracy: Percentage accuracy (100 - WER)
        wer: Word error rate percentage (errors / num_words * 100)
        reference: Original reference text
        hypothesis: Original hypothesis text
        alignment: Full DP alignment (aligned tokens + per-token operations).
            Optional and defaults to None so existing call sites that
            construct UtteranceResult with keyword arguments (e.g.
            benchmark.py) continue to work unchanged.
    """
    correct: int
    substitutions: int
    deletions: int
    insertions: int
    num_words: int
    errors: int
    accuracy: float
    wer: float
    reference: str
    hypothesis: str
    alignment: Optional[AlignmentResult] = None


@dataclass
class CorpusResult:
    """
    Aggregated metrics for a corpus.

    Attributes:
        total_utterances: Number of utterances
        total_reference_words: Total reference words across corpus
        correct: Total correct matches
        substitutions: Total substitutions
        deletions: Total deletions
        insertions: Total insertions
        errors: Total errors (substitutions + deletions + insertions)
        accuracy: Corpus accuracy percentage (100 - Corpus WER)
        wer: Corpus WER percentage (errors / reference_words * 100)
    """
    total_utterances: int
    total_reference_words: int
    correct: int
    substitutions: int
    deletions: int
    insertions: int
    errors: int
    accuracy: float
    wer: float


class Evaluator:
    """
    Evaluator for computing WER and alignment metrics.

    Uses dynamic programming Levenshtein alignment at the word level,
    operating on final decoded text (reference.split() / hypothesis.split()
    after normalization) -- not on subword/BPE/character tokens.
    """

    def __init__(self):
        """Initialize the evaluator."""
        pass

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.

        Splits on whitespace and trims punctuation from token edges only.
        Does NOT use a `\\w`-based regex to extract tokens, because that
        breaks apart Indic-script words at every combining vowel sign /
        matra (see module-level comment on _EDGE_STRIP_CHARS) -- e.g. a
        3-codepoint word (consonant + vowel-sign + consonant) would get
        split into two single-consonant tokens with the vowel sign
        silently discarded.

        Args:
            text: Input text string

        Returns:
            List of words, each fully intact (including matras/combining marks)
        """
        # Normalize: lowercase, collapse whitespace
        text = text.strip().lower().replace("<unk","").replace("<unk>","").replace("unk","").replace("unk>","")
        raw_tokens = text.split()

        words = []
        for tok in raw_tokens:
            tok = tok.strip(_EDGE_STRIP_CHARS)
            if tok:
                words.append(tok)
        return words

    def _align(self, ref_tokens: List[str], hyp_tokens: List[str]) -> AlignmentResult:
        """
        Align reference and hypothesis tokens using Levenshtein DP.

        Args:
            ref_tokens: List of reference tokens
            hyp_tokens: List of hypothesis tokens

        Returns:
            AlignmentResult with aligned tokens and statistics
        """
        n = len(ref_tokens)
        m = len(hyp_tokens)

        # Initialize DP matrices
        # dp[i][j] = minimum cost to align ref[:i] and hyp[:j]
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        # backpointer: 0=diag, 1=up, 2=left
        bp = [[0] * (m + 1) for _ in range(n + 1)]

        # Initialize first row and column
        for i in range(n + 1):
            dp[i][0] = i  # deletion cost
        for j in range(m + 1):
            dp[0][j] = j  # insertion cost

        # Fill DP matrix
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                # Cost for match/substitution
                cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1

                # Calculate three possible operations
                diag = dp[i - 1][j - 1] + cost  # match/substitution
                up = dp[i - 1][j] + 1            # deletion
                left = dp[i][j - 1] + 1          # insertion

                # Choose minimum cost
                if diag <= up and diag <= left:
                    dp[i][j] = diag
                    bp[i][j] = 0  # diagonal
                elif up <= left:
                    dp[i][j] = up
                    bp[i][j] = 1  # up (deletion)
                else:
                    dp[i][j] = left
                    bp[i][j] = 2  # left (insertion)

        # Traceback to get alignment
        aligned_ref = []
        aligned_hyp = []
        operations = []

        i, j = n, m
        while i > 0 or j > 0:
            if i > 0 and j > 0 and bp[i][j] == 0:
                # Match or substitution
                if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                    operations.append('C')
                else:
                    operations.append('S')
                aligned_ref.append(ref_tokens[i - 1])
                aligned_hyp.append(hyp_tokens[j - 1])
                i -= 1
                j -= 1
            elif i > 0 and (j == 0 or bp[i][j] == 1):
                # Deletion
                operations.append('D')
                aligned_ref.append(ref_tokens[i - 1])
                aligned_hyp.append('*')
                i -= 1
            else:
                # Insertion
                operations.append('I')
                aligned_ref.append('*')
                aligned_hyp.append(hyp_tokens[j - 1])
                j -= 1

        # Reverse alignments (they were built from end to start)
        aligned_ref.reverse()
        aligned_hyp.reverse()
        operations.reverse()

        # Compute statistics
        correct = sum(1 for op in operations if op == 'C')
        substitutions = sum(1 for op in operations if op == 'S')
        deletions = sum(1 for op in operations if op == 'D')
        insertions = sum(1 for op in operations if op == 'I')

        return AlignmentResult(
            aligned_ref=aligned_ref,
            aligned_hyp=aligned_hyp,
            operations=operations,
            correct=correct,
            substitutions=substitutions,
            deletions=deletions,
            insertions=insertions
        )

    @staticmethod
    def _wer_accuracy(errors: int, num_words: int) -> "tuple[float, float]":
        """
        Compute WER and Accuracy from error count and reference word count.

        WER      = Errors / Reference_Words * 100
        Accuracy = 100 - WER

        Args:
            errors: Total errors (sub + del + ins)
            num_words: Number of reference words

        Returns:
            (wer, accuracy) tuple. Both are 0.0 when num_words == 0.
        """
        if num_words <= 0:
            return 0.0, 0.0
        wer = errors / num_words * 100
        accuracy = 100.0 - wer
        return wer, accuracy

    def evaluate_utterance(self, reference: str, hypothesis: str) -> UtteranceResult:
        """
        Evaluate a single utterance.

        Args:
            reference: Reference transcription
            hypothesis: Hypothesis transcription

        Returns:
            UtteranceResult with computed metrics, including the full
            DP alignment (result.alignment) for downstream reporting.
        """
        # Tokenize
        ref_tokens = self._tokenize(reference)
        hyp_tokens = self._tokenize(hypothesis)

        # Align
        alignment = self._align(ref_tokens, hyp_tokens)

        # Compute metrics
        num_words = len(ref_tokens)
        errors = alignment.substitutions + alignment.deletions + alignment.insertions
        wer, accuracy = self._wer_accuracy(errors, num_words)

        return UtteranceResult(
            correct=alignment.correct,
            substitutions=alignment.substitutions,
            deletions=alignment.deletions,
            insertions=alignment.insertions,
            num_words=num_words,
            errors=errors,
            accuracy=accuracy,
            wer=wer,
            reference=reference,
            hypothesis=hypothesis,
            alignment=alignment
        )

    def evaluate_corpus(self, utterance_results: List[UtteranceResult]) -> CorpusResult:
        """
        Aggregate utterance results into corpus metrics.

        Corpus WER/Accuracy are computed from accumulated totals, NOT by
        averaging per-utterance WER/Accuracy values.

        Args:
            utterance_results: List of utterance results

        Returns:
            CorpusResult with aggregated metrics
        """
        if not utterance_results:
            return CorpusResult(
                total_utterances=0,
                total_reference_words=0,
                correct=0,
                substitutions=0,
                deletions=0,
                insertions=0,
                errors=0,
                accuracy=0.0,
                wer=0.0
            )

        # Accumulate metrics across all utterances
        total_utts = len(utterance_results)
        total_ref_words = sum(r.num_words for r in utterance_results)
        total_correct = sum(r.correct for r in utterance_results)
        total_sub = sum(r.substitutions for r in utterance_results)
        total_del = sum(r.deletions for r in utterance_results)
        total_ins = sum(r.insertions for r in utterance_results)
        total_errors = total_sub + total_del + total_ins

        wer, accuracy = self._wer_accuracy(total_errors, total_ref_words)

        return CorpusResult(
            total_utterances=total_utts,
            total_reference_words=total_ref_words,
            correct=total_correct,
            substitutions=total_sub,
            deletions=total_del,
            insertions=total_ins,
            errors=total_errors,
            accuracy=accuracy,
            wer=wer
        )

    def get_utterance_metrics(self, reference: str, hypothesis: str) -> Dict[str, Any]:
        """
        Convenience method to get all metrics for an utterance.

        Args:
            reference: Reference transcription
            hypothesis: Hypothesis transcription

        Returns:
            Dictionary with all metrics
        """
        result = self.evaluate_utterance(reference, hypothesis)
        return {
            'correct': result.correct,
            'substitutions': result.substitutions,
            'deletions': result.deletions,
            'insertions': result.insertions,
            'num_words': result.num_words,
            'errors': result.errors,
            'accuracy': result.accuracy,
            'wer': result.wer,
            'reference': result.reference,
            'hypothesis': result.hypothesis
        }
