"""
SAT Evaluator for TinyRecursiveModels (Alternate-TRM Style)

Task: Predict which literals in the flattened formula are satisfied by a solution.

Evaluation metrics:
- Token accuracy: % of correctly predicted tokens (including 0 for unsatisfied)
- Satisfiability rate: % of predictions that produce a valid satisfying assignment
"""
from typing import Dict, Optional
import os
import json

import torch
import numpy as np
import torch.distributed as dist

from dataset.common import PuzzleDatasetMetadata


# Token encoding constants (must match dataset/build_sat_dataset.py)
PAD = 0
NUM_VARS = 50
VOCAB_SIZE = 2 * NUM_VARS + 1  # 101
SEQ_LEN = 654  # MAX_CLAUSES * 3 = 218 * 3


def token_to_literal(token: int) -> int:
    """
    Convert a token back to a literal (for debugging).

    Args:
        token: Token ID (0-100)

    Returns:
        Literal (e.g., 7 or -3), or 0 for PAD
    """
    if token == 0:
        return 0
    elif 1 <= token <= NUM_VARS:
        # Positive literal: token 1-50 → variables 1-50
        return token
    elif NUM_VARS < token <= 2 * NUM_VARS:
        # Negative literal: token 51-100 → variables -1 to -50
        return -(token - NUM_VARS)
    else:
        return 0


def check_satisfiability(input_tokens: np.ndarray, pred_tokens: np.ndarray) -> bool:
    """
    Check if predicted assignment satisfies the CNF formula.

    Args:
        input_tokens: Input tokens representing the flattened CNF formula
        pred_tokens: Predicted tokens (non-zero means literal is satisfied)

    Returns:
        True if the predicted assignment satisfies all clauses, False otherwise
    """
    # Extract assignment from predictions
    # If pred_token is non-zero, the literal at that position is satisfied
    # We need to build a variable assignment from this
    assignment = {}  # var -> True/False

    for i, (input_tok, pred_tok) in enumerate(zip(input_tokens, pred_tokens)):
        if input_tok == PAD:
            break  # Reached padding

        # Decode the input literal
        literal = token_to_literal(input_tok)
        if literal == 0:
            continue

        var = abs(literal)
        is_positive = (literal > 0)

        # If prediction is non-zero, this literal is satisfied
        if pred_tok != 0:
            # This literal is satisfied, so set variable accordingly
            assignment[var] = is_positive

    # Reconstruct clauses from input tokens (every 3 tokens = 1 clause)
    clauses = []
    for i in range(0, len(input_tokens), 3):
        if input_tokens[i] == PAD:
            break

        clause = []
        for j in range(3):
            if i + j < len(input_tokens):
                literal = token_to_literal(input_tokens[i + j])
                if literal != 0:
                    clause.append(literal)

        if clause:
            clauses.append(clause)

    # Check if assignment satisfies all clauses
    for clause in clauses:
        clause_satisfied = False
        for literal in clause:
            var = abs(literal)
            is_positive = (literal > 0)

            # Check if this literal is satisfied by the assignment
            if var in assignment:
                if assignment[var] == is_positive:
                    clause_satisfied = True
                    break

        if not clause_satisfied:
            return False  # Found an unsatisfied clause

    return True  # All clauses satisfied


class SAT:
    """SAT evaluator for TinyRecursiveModels (Alternate-TRM style)."""

    # Required outputs from model
    required_outputs = {"inputs", "labels", "preds"}

    def __init__(self, data_path: str, eval_metadata: PuzzleDatasetMetadata, **kwargs):
        """
        Initialize SAT evaluator.

        Args:
            data_path: Path to dataset (not used for SAT, but required by interface)
            eval_metadata: Dataset metadata
            **kwargs: Additional configuration (ignored)
        """
        self.eval_metadata = eval_metadata
        self.seq_len = SEQ_LEN
        self.blank_identifier_id = eval_metadata.blank_identifier_id

        # Accumulator state
        self._reset_state()

    def _reset_state(self):
        """Reset accumulator state for new evaluation."""
        self.correct_tokens = 0
        self.total_tokens = 0
        self.num_instances = 0
        self.satisfiable_instances = 0

    def begin_eval(self):
        """Called at the beginning of evaluation."""
        self._reset_state()

    def update_batch(self, batch: Dict[str, torch.Tensor], preds: Dict[str, torch.Tensor]):
        """
        Process a batch and accumulate metrics.

        Args:
            batch: Batch data containing inputs, labels, etc.
            preds: Model predictions
        """
        # Get required tensors
        inputs = batch["inputs"].cpu().numpy()
        labels = batch["labels"].cpu().numpy()
        predictions = preds["preds"].cpu().numpy()

        # Get puzzle identifiers to filter out padding
        puzzle_identifiers = batch.get("puzzle_identifiers", None)
        if puzzle_identifiers is not None:
            mask = (puzzle_identifiers != self.blank_identifier_id).cpu().numpy()
            inputs = inputs[mask]
            labels = labels[mask]
            predictions = predictions[mask]

        # Process each instance in batch
        batch_size = inputs.shape[0]
        for i in range(batch_size):
            # Skip completely padded instances
            if np.all(inputs[i] == PAD):
                continue

            self.num_instances += 1

            # Token-level accuracy (matching alternate-TRM)
            # In the new format, ALL positions are valid (including 0 for unsatisfied literals)
            # We only ignore positions where input is PAD (padding at the end)

            # Find the last non-pad position
            non_pad_positions = np.where(inputs[i] != PAD)[0]
            if len(non_pad_positions) == 0:
                continue

            last_valid_idx = non_pad_positions[-1] + 1

            # Evaluate only non-padded positions
            correct = (predictions[i][:last_valid_idx] == labels[i][:last_valid_idx])
            self.correct_tokens += correct.sum()
            self.total_tokens += last_valid_idx

            # Check if prediction is satisfiable
            if check_satisfiability(inputs[i], predictions[i]):
                self.satisfiable_instances += 1

    def result(
        self,
        save_path: Optional[str],
        rank: int,
        world_size: int,
        group: Optional[dist.ProcessGroup]
    ) -> Optional[Dict[str, float]]:
        """
        Compute and return final metrics.

        Args:
            save_path: Path to save results (unused for SAT)
            rank: Process rank
            world_size: Number of processes
            group: Process group for distributed reduction

        Returns:
            Dictionary of metrics (only on rank 0, None otherwise)
        """
        # Create tensor with all metrics for reduction
        local_metrics = torch.tensor([
            float(self.correct_tokens),
            float(self.total_tokens),
            float(self.num_instances),
            float(self.satisfiable_instances)
        ], dtype=torch.float64)

        # Reduce across all ranks
        if world_size > 1 and group is not None:
            dist.all_reduce(local_metrics, op=dist.ReduceOp.SUM, group=group)

        # Only rank 0 returns metrics
        if rank != 0:
            return None

        # Extract reduced values
        correct_tokens = local_metrics[0].item()
        total_tokens = local_metrics[1].item()
        num_instances = local_metrics[2].item()
        satisfiable_instances = local_metrics[3].item()

        # Compute final metrics
        metrics = {
            "sat/token_accuracy": correct_tokens / total_tokens if total_tokens > 0 else 0.0,
            "sat/satisfiability_rate": satisfiable_instances / num_instances if num_instances > 0 else 0.0,
            "sat/num_instances": num_instances,
        }

        if save_path is not None:
            with open(os.path.join(save_path, "submission.json"), "w") as f:
                json.dump(metrics, f)

        return metrics

    def end_eval(self) -> Dict[str, float]:
        """
        Called at the end of evaluation to return final metrics.

        Returns:
            Dictionary of metrics
        """
        return self.result(save_path=None, rank=0, world_size=1, group=None)
