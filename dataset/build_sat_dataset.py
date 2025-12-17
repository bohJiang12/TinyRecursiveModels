"""
SAT Dataset Preprocessing (Alternate-TRM Style)

Converts DIMACS CNF files to the flattened literal satisfaction task.

Encoding:
- Input: Flattened clause literals as tokens
- Token 0: PAD
- Tokens 1-50: Positive literals (1, 2, ..., 50)
- Tokens 51-100: Negative literals (-1, -2, ..., -50)
- Label: Same token if satisfied by solution, 0 if unsatisfied

This matches the alternate-TRM implementation where the task is to predict
which literals in the formula are satisfied (not to predict the solution itself).
"""
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import os
import argparse

from common import PuzzleDatasetMetadata

# Constants
NUM_VARS = 50
VOCAB_SIZE = 2 * NUM_VARS + 1  # 101: includes PAD at index 0
MAX_CLAUSES = 218  # From .cnf files
TOKENS_PER_FORMULA = MAX_CLAUSES * 3  # 654
SEQ_LEN = TOKENS_PER_FORMULA  # 654


def parse_cnf(content: str) -> Tuple[int, List[List[int]], Optional[List[int]]]:
    """Parse a DIMACS CNF file content into (num_vars, clauses, solution)."""
    num_vars: Optional[int] = None
    clauses: List[List[int]] = []
    current_clause: List[int] = []
    solution: Optional[List[int]] = None

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c") or line.startswith("s"):
            continue

        if line.startswith("v"):
            # Parse solution line
            solution = [int(x) for x in line.split()[1:] if int(x) != 0]
            continue

        if line.startswith("p"):
            parts = line.split()
            if len(parts) < 4 or parts[1].lower() != "cnf":
                raise ValueError("Invalid CNF header (expected 'p cnf <vars> <clauses>').")
            num_vars = int(parts[2])
            continue

        for token in line.split():
            lit = int(token)
            if lit == 0:
                if not current_clause:
                    raise ValueError("Clause terminator encountered without literals.")
                clauses.append(current_clause)
                current_clause = []
            else:
                current_clause.append(lit)

    if current_clause:
        raise ValueError("Missing clause terminator at end of CNF file.")
    if num_vars is None:
        raise ValueError("CNF header not found.")

    return num_vars, clauses, solution


def cadical_solve_simple(clauses: List[List[int]]) -> Optional[List[int]]:
    """
    Simple SAT solver using subprocess call to cadical.

    Returns:
        List of literals representing the solution, or None if UNSAT
    """
    import subprocess
    import tempfile

    if not clauses:
        return []

    max_var = 0
    for clause in clauses:
        for lit in clause:
            max_var = max(max_var, abs(lit))

    if max_var == 0:
        return []

    # Serialize CNF
    cnf_content = f"p cnf {max_var} {len(clauses)}\n"
    for clause in clauses:
        cnf_content += " ".join(str(lit) for lit in clause) + " 0\n"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".cnf", delete=False) as cnf_file:
        cnf_path = cnf_file.name
        cnf_file.write(cnf_content)
        cnf_file.flush()

    try:
        try:
            result = subprocess.run(
                ["cadical", "-q", cnf_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
        except FileNotFoundError as err:
            raise RuntimeError("cadical binary not found in PATH") from err

        if result.returncode not in (10, 20):
            raise RuntimeError(
                f"cadical returned unexpected code {result.returncode}: {result.stderr.strip()}"
            )

        if result.returncode == 20 or "UNSAT" in result.stdout:
            return None

        model: List[int] = []
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line or line[0] != "v":
                continue
            for token in line.split()[1:]:
                if token == "0":
                    continue
                model.append(int(token))

        return model if model or result.returncode == 10 else None
    finally:
        try:
            os.remove(cnf_path)
        except OSError:
            pass


def encode_clauses(clauses: np.ndarray) -> np.ndarray:
    """
    Flatten clauses into token sequence.

    Positive literal k → token k
    Negative literal -k → token (NUM_VARS + k)

    Args:
        clauses: 2D array of shape (num_clauses, 3) with literals

    Returns:
        1D token array
    """
    flat = clauses.reshape(-1).astype(np.int32)
    # Map: positive k stays k, negative -k becomes NUM_VARS - (-k) = NUM_VARS + k
    tokens = np.where(flat > 0, flat, NUM_VARS - flat).astype(np.int32)
    return tokens


def encode_satisfied_literals(clauses: np.ndarray, tokens: np.ndarray, model: List[int]) -> np.ndarray:
    """
    Return tokens for literals satisfied by the solver assignment.
    Unsatisfied entries are zero.

    Args:
        clauses: 2D clause array
        tokens: Encoded token sequence
        model: List of literals from solver (e.g., [1, -2, 3, ...])

    Returns:
        Label array: satisfied positions get input token, unsatisfied get 0
    """
    # Build assignment map from model
    assignment = np.zeros(NUM_VARS + 1, dtype=np.bool_)
    for lit in model:
        if lit == 0:
            continue
        var = abs(lit)
        if var <= NUM_VARS:
            assignment[var] = lit > 0

    # Check each literal in flattened clauses
    flat_clauses = clauses.reshape(-1)
    satisfied_mask = np.zeros(flat_clauses.size, dtype=np.bool_)

    for idx, lit in enumerate(flat_clauses):
        var = abs(lit)
        if var == 0:
            continue
        value = assignment[var]
        # Literal is satisfied if:
        # - positive literal and variable is True
        # - negative literal and variable is False
        satisfied_mask[idx] = value if lit > 0 else (not value)

    # Create labels: copy token if satisfied, else 0
    labels = np.zeros_like(tokens, dtype=np.int32)
    labels[satisfied_mask] = tokens[satisfied_mask]

    return labels


def process_single_file(cnf_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """
    Process a single DIMACS CNF file.

    Returns:
        (input_tokens, label_tokens, is_sat)
        - For SAT instances: labels contain satisfied literal tokens
        - For UNSAT instances: labels are all 0 (no literals satisfied)
    """
    # Read and parse CNF file
    with open(cnf_path, 'r') as f:
        content = f.read()

    num_vars, clauses_list, solution = parse_cnf(content)

    if num_vars != NUM_VARS:
        raise ValueError(f"{cnf_path}: Expected {NUM_VARS} variables, got {num_vars}")

    # Convert to numpy array
    clauses_arr = np.array(clauses_list, dtype=np.int32)

    # Encode input
    tokens = encode_clauses(clauses_arr)

    # Handle SAT vs UNSAT
    if solution is None:
        # UNSAT: All labels are 0 (no literals satisfied)
        labels = np.zeros_like(tokens, dtype=np.int32)
        return tokens, labels, True
    else:
        # SAT: Encode satisfied literals
        labels = encode_satisfied_literals(clauses_arr, tokens, solution)
        return tokens, labels, True


def process_file_batch(file_paths: List[Path]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Process a batch of files in a worker process."""
    results = []
    for cnf_path in file_paths:
        try:
            tokens, labels, is_sat = process_single_file(cnf_path)
            if is_sat:
                results.append((tokens, labels))
        except Exception as e:
            print(f"Error processing {cnf_path}: {e}")
    return results


def build_dataset(
    input_dir: Path,
    output_dir: Path,
    split_name: str,
    num_workers: int = 8,
    batch_size: int = 100
):
    """
    Build dataset from DIMACS files.

    Args:
        input_dir: Directory containing .cnf files
        output_dir: Output directory for processed data
        split_name: Split name (train/test)
        num_workers: Number of parallel workers
        batch_size: Files per worker batch
    """
    # Find all CNF files
    cnf_files = sorted(list(input_dir.glob("*.cnf")))

    if not cnf_files:
        raise ValueError(f"No .cnf files found in {input_dir}")

    print(f"Found {len(cnf_files)} CNF files in {input_dir}")

    # Create batches for parallel processing
    file_batches = [cnf_files[i:i+batch_size] for i in range(0, len(cnf_files), batch_size)]

    all_inputs = []
    all_labels = []

    # Process files in parallel
    if num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(process_file_batch, batch): batch for batch in file_batches}

            for future in as_completed(futures):
                batch_results = future.result()
                for tokens, labels in batch_results:
                    all_inputs.append(tokens)
                    all_labels.append(labels)

                print(f"Progress: {len(all_inputs)}/{len(cnf_files)} SAT instances")
    else:
        for batch in file_batches:
            batch_results = process_file_batch(batch)
            for tokens, labels in batch_results:
                all_inputs.append(tokens)
                all_labels.append(labels)

            print(f"Progress: {len(all_inputs)}/{len(cnf_files)} SAT instances")

    if not all_inputs:
        raise ValueError("No SAT instances successfully processed!")

    print(f"Successfully processed {len(all_inputs)} SAT instances")

    # Pad sequences to SEQ_LEN with random clause permutation (data augmentation)
    num_examples = len(all_inputs)
    inputs_arr = np.zeros((num_examples, SEQ_LEN), dtype=np.int32)
    labels_arr = np.zeros((num_examples, SEQ_LEN), dtype=np.int32)

    # Create RNG for clause permutation (seed based on split name for reproducibility)
    perm_seed = hash(split_name) % (2**32)
    perm_rng = np.random.default_rng(perm_seed)
    total_triplet_slots = SEQ_LEN // 3  # 218 for 654 sequence length

    for idx, (tokens, labels) in enumerate(zip(all_inputs, all_labels)):
        seq_len = len(tokens)
        if seq_len > SEQ_LEN:
            raise ValueError(f"Example {idx} has length {seq_len} > {SEQ_LEN}")

        if seq_len == 0:
            continue

        if seq_len % 3 != 0:
            raise ValueError(f"Example {idx} has length {seq_len} not divisible by 3")

        # Reshape into clauses (triplets)
        clause_count = seq_len // 3
        input_triplets = tokens.reshape(clause_count, 3)
        label_triplets = labels.reshape(clause_count, 3)

        # Generate random permutation of clause positions
        clause_perm = perm_rng.permutation(total_triplet_slots)[:clause_count]

        # Place clauses at random positions (rest remain as PAD=0)
        inputs_arr[idx].reshape(total_triplet_slots, 3)[clause_perm] = input_triplets
        labels_arr[idx].reshape(total_triplet_slots, 3)[clause_perm] = label_triplets

    # Create puzzle metadata arrays
    puzzle_identifiers = np.zeros(num_examples, dtype=np.int32)
    puzzle_indices = np.arange(num_examples + 1, dtype=np.int32)
    group_indices = np.arange(num_examples + 1, dtype=np.int32)

    # Save arrays
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    np.save(split_dir / "all__inputs.npy", inputs_arr)
    np.save(split_dir / "all__labels.npy", labels_arr)
    np.save(split_dir / "all__puzzle_identifiers.npy", puzzle_identifiers)
    np.save(split_dir / "all__puzzle_indices.npy", puzzle_indices)
    np.save(split_dir / "all__group_indices.npy", group_indices)

    # Create metadata
    metadata = PuzzleDatasetMetadata(
        seq_len=SEQ_LEN,
        vocab_size=VOCAB_SIZE,
        pad_id=-1,  # Matching alternate-TRM (but data uses 0)
        ignore_label_id=-1,  # Matching alternate-TRM (but data uses 0 as valid target)
        blank_identifier_id=-1,  # Matching alternate-TRM
        num_puzzle_identifiers=1,
        total_groups=num_examples,
        mean_puzzle_examples=1.0,
        total_puzzles=num_examples,
        sets=["all"],
    )

    with open(split_dir / "dataset.json", "w") as f:
        json.dump(metadata.model_dump(), f, indent=2)

    # Save identifiers (at root level)
    identifiers_path = output_dir / "identifiers.json"
    if not identifiers_path.exists():
        with open(identifiers_path, "w") as f:
            json.dump(["3sat"], f)

    print(f"\nDataset saved to {split_dir}/")
    print(f"  - {num_examples} examples")
    print(f"  - Sequence length: {SEQ_LEN}")
    print(f"  - Vocab size: {VOCAB_SIZE}")


def process_balanced_dataset(
    sat_dir: Path,
    unsat_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 8
):
    """
    Process balanced SAT/UNSAT dataset and create train/dev/test splits.

    Args:
        sat_dir: Directory containing SAT .cnf files (with solutions)
        unsat_dir: Directory containing UNSAT .cnf files (no solutions)
        output_dir: Output directory for preprocessed data
        train_ratio: Ratio of training data (default: 0.8)
        dev_ratio: Ratio of development data (default: 0.1)
        seed: Random seed for splitting
        num_workers: Number of parallel workers
    """
    test_ratio = 1.0 - train_ratio - dev_ratio
    print(f"Processing balanced SAT/UNSAT dataset")
    print(f"SAT directory: {sat_dir}")
    print(f"UNSAT directory: {unsat_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Train/dev/test split: {train_ratio:.0%} / {dev_ratio:.0%} / {test_ratio:.0%}")
    print(f"Sequence length: {SEQ_LEN}")
    print(f"Vocab size: {VOCAB_SIZE}")
    print("=" * 80)

    # Find all CNF files in both directories
    sat_files = sorted(list(sat_dir.glob("*.cnf")))
    unsat_files = sorted(list(unsat_dir.glob("*.cnf")))

    print(f"\nFound {len(sat_files)} SAT files")
    print(f"Found {len(unsat_files)} UNSAT files")

    if len(sat_files) == 0 or len(unsat_files) == 0:
        raise ValueError("Need both SAT and UNSAT files for balanced dataset")

    # Balance the dataset: use minimum of both
    min_count = min(len(sat_files), len(unsat_files))
    print(f"\nUsing {min_count} instances from each (balanced)")

    # Randomly sample to balance
    np.random.seed(seed)
    sat_indices = np.random.choice(len(sat_files), min_count, replace=False)
    unsat_indices = np.random.choice(len(unsat_files), min_count, replace=False)

    sat_files_selected = [sat_files[i] for i in sat_indices]
    unsat_files_selected = [unsat_files[i] for i in unsat_indices]

    # Combine and label
    all_files = sat_files_selected + unsat_files_selected
    all_labels = ['SAT'] * len(sat_files_selected) + ['UNSAT'] * len(unsat_files_selected)

    # Shuffle together
    combined = list(zip(all_files, all_labels))
    np.random.shuffle(combined)
    all_files, all_labels = zip(*combined)

    # Split into train/dev/test
    total = len(all_files)
    train_split_idx = int(total * train_ratio)
    dev_split_idx = int(total * (train_ratio + dev_ratio))

    splits = {
        'train': (all_files[:train_split_idx], all_labels[:train_split_idx]),
        'test': (all_files[train_split_idx:dev_split_idx], all_labels[train_split_idx:dev_split_idx]),
        'test-holdout': (all_files[dev_split_idx:], all_labels[dev_split_idx:])
    }

    # Process each split
    for split_name, (files, labels) in splits.items():
        if len(files) == 0:
            continue

        sat_count = sum(1 for l in labels if l == 'SAT')
        unsat_count = sum(1 for l in labels if l == 'UNSAT')

        print(f"\n{'-'*80}")
        print(f"Processing {split_name} split...")
        print(f"  Total: {len(files)} files ({sat_count} SAT, {unsat_count} UNSAT)")
        print(f"{'-'*80}")

        build_balanced_split(
            files=files,
            labels=labels,
            output_dir=output_dir,
            split_name=split_name,
            num_workers=num_workers
        )

    print("\n" + "=" * 80)
    print("Balanced dataset preprocessing complete!")
    print(f"  Total instances: {total}")
    print(f"  SAT: {total // 2}, UNSAT: {total // 2}")
    print("=" * 80)


def build_balanced_split(
    files: list,
    labels: list,
    output_dir: Path,
    split_name: str,
    num_workers: int = 8
):
    """
    Build a single split from a list of files.

    Args:
        files: List of file paths
        labels: List of 'SAT' or 'UNSAT' labels
        output_dir: Output directory
        split_name: Split name (train/test/test-holdout)
        num_workers: Number of parallel workers
    """
    # Process files in parallel
    all_inputs = []
    all_labels_data = []

    # Create batches
    batch_size = 100
    file_batches = [files[i:i+batch_size] for i in range(0, len(files), batch_size)]

    if num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(process_file_batch, batch): batch for batch in file_batches}

            for future in as_completed(futures):
                batch_results = future.result()
                for tokens, labels_arr in batch_results:
                    all_inputs.append(tokens)
                    all_labels_data.append(labels_arr)

                print(f"Progress: {len(all_inputs)}/{len(files)} instances")
    else:
        for batch in file_batches:
            batch_results = process_file_batch(batch)
            for tokens, labels_arr in batch_results:
                all_inputs.append(tokens)
                all_labels_data.append(labels_arr)

            print(f"Progress: {len(all_inputs)}/{len(files)} instances")

    if not all_inputs:
        raise ValueError("No instances successfully processed!")

    print(f"Successfully processed {len(all_inputs)} instances")

    # Pad sequences to SEQ_LEN with random clause permutation (data augmentation)
    num_examples = len(all_inputs)
    inputs_arr = np.zeros((num_examples, SEQ_LEN), dtype=np.int32)
    labels_arr = np.zeros((num_examples, SEQ_LEN), dtype=np.int32)

    # Create RNG for clause permutation (seed based on split name for reproducibility)
    perm_seed = hash(split_name) % (2**32)
    perm_rng = np.random.default_rng(perm_seed)
    total_triplet_slots = SEQ_LEN // 3  # 218 for 654 sequence length

    for idx, (tokens, labels_data) in enumerate(zip(all_inputs, all_labels_data)):
        seq_len = len(tokens)
        if seq_len > SEQ_LEN:
            raise ValueError(f"Example {idx} has length {seq_len} > {SEQ_LEN}")

        if seq_len == 0:
            continue

        if seq_len % 3 != 0:
            raise ValueError(f"Example {idx} has length {seq_len} not divisible by 3")

        # Reshape into clauses (triplets)
        clause_count = seq_len // 3
        input_triplets = tokens.reshape(clause_count, 3)
        label_triplets = labels_data.reshape(clause_count, 3)

        # Generate random permutation of clause positions
        clause_perm = perm_rng.permutation(total_triplet_slots)[:clause_count]

        # Place clauses at random positions (rest remain as PAD=0)
        inputs_arr[idx].reshape(total_triplet_slots, 3)[clause_perm] = input_triplets
        labels_arr[idx].reshape(total_triplet_slots, 3)[clause_perm] = label_triplets

    # Create puzzle metadata arrays
    puzzle_identifiers = np.zeros(num_examples, dtype=np.int32)
    puzzle_indices = np.arange(num_examples + 1, dtype=np.int32)
    group_indices = np.arange(num_examples + 1, dtype=np.int32)

    # Save arrays
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    np.save(split_dir / "all__inputs.npy", inputs_arr)
    np.save(split_dir / "all__labels.npy", labels_arr)
    np.save(split_dir / "all__puzzle_identifiers.npy", puzzle_identifiers)
    np.save(split_dir / "all__puzzle_indices.npy", puzzle_indices)
    np.save(split_dir / "all__group_indices.npy", group_indices)

    # Create metadata
    metadata = PuzzleDatasetMetadata(
        seq_len=SEQ_LEN,
        vocab_size=VOCAB_SIZE,
        pad_id=-1,
        ignore_label_id=-1,
        blank_identifier_id=-1,
        num_puzzle_identifiers=1,
        total_groups=num_examples,
        mean_puzzle_examples=1.0,
        total_puzzles=num_examples,
        sets=["all"],
    )

    with open(split_dir / "dataset.json", "w") as f:
        json.dump(metadata.model_dump(), f, indent=2)

    # Save identifiers (at root level)
    identifiers_path = output_dir / "identifiers.json"
    if not identifiers_path.exists():
        with open(identifiers_path, "w") as f:
            json.dump(["3sat"], f)

    print(f"\nDataset saved to {split_dir}/")
    print(f"  - {num_examples} examples")
    print(f"  - Sequence length: {SEQ_LEN}")
    print(f"  - Vocab size: {VOCAB_SIZE}")


def process_sat_only_train(
    sat_dir: Path,
    unsat_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    seed: int = 42,
    num_workers: int = 8
):
    """
    Process dataset with SAT-only training and balanced SAT+UNSAT test set.

    This addresses class imbalance by:
    - Training on SAT instances only (~44% zeros, ~56% satisfied)
    - Testing on balanced SAT+UNSAT mix

    Args:
        sat_dir: Directory containing SAT .cnf files (with solutions)
        unsat_dir: Directory containing UNSAT .cnf files (no solutions)
        output_dir: Output directory for preprocessed data
        train_ratio: Ratio of SAT instances for training (default: 0.8)
        seed: Random seed for splitting
        num_workers: Number of parallel workers
    """
    print(f"Processing SAT-only training dataset with balanced test set")
    print(f"SAT directory: {sat_dir}")
    print(f"UNSAT directory: {unsat_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Train/Test split: {train_ratio:.0%} / {(1-train_ratio):.0%}")
    print(f"=" * 80)

    # Find all CNF files
    sat_files = sorted(list(sat_dir.glob("*.cnf")))
    unsat_files = sorted(list(unsat_dir.glob("*.cnf")))

    print(f"\nFound {len(sat_files)} SAT files")
    print(f"Found {len(unsat_files)} UNSAT files")

    if len(sat_files) == 0 or len(unsat_files) == 0:
        raise ValueError("Need both SAT and UNSAT files")

    # Split SAT files for training
    np.random.seed(seed)
    sat_indices = np.random.permutation(len(sat_files))
    sat_train_count = int(len(sat_files) * train_ratio)
    sat_train_files = [sat_files[i] for i in sat_indices[:sat_train_count]]
    sat_test_files = [sat_files[i] for i in sat_indices[sat_train_count:]]

    print(f"\nSAT split: {len(sat_train_files)} train, {len(sat_test_files)} test")

    # Balance test set with UNSAT
    min_test_count = min(len(sat_test_files), len(unsat_files))

    # Sample UNSAT files for test set
    unsat_indices = np.random.permutation(len(unsat_files))
    unsat_test_files = [unsat_files[i] for i in unsat_indices[:min_test_count]]

    # Combine and shuffle test files (balanced SAT+UNSAT)
    test_files = sat_test_files[:min_test_count] + unsat_test_files
    test_labels = ['SAT'] * min_test_count + ['UNSAT'] * min_test_count

    combined = list(zip(test_files, test_labels))
    np.random.shuffle(combined)
    test_files, test_labels = zip(*combined)

    print(f"\nDataset configuration:")
    print(f"  Train: {len(sat_train_files)} SAT instances only")
    print(f"  Test: {len(test_files)} balanced ({sum(1 for l in test_labels if l == 'SAT')} SAT, {sum(1 for l in test_labels if l == 'UNSAT')} UNSAT)")

    # Process train split (SAT only)
    print(f"\n{'-'*80}")
    print(f"Processing train split (SAT only)...")
    print(f"{'-'*80}")

    build_balanced_split(
        files=sat_train_files,
        labels=['SAT'] * len(sat_train_files),
        output_dir=output_dir,
        split_name='train',
        num_workers=num_workers
    )

    # Process test split (balanced)
    sat_count = sum(1 for l in test_labels if l == 'SAT')
    unsat_count = sum(1 for l in test_labels if l == 'UNSAT')

    print(f"\n{'-'*80}")
    print(f"Processing test split (balanced)...")
    print(f"  Total: {len(test_files)} ({sat_count} SAT, {unsat_count} UNSAT)")
    print(f"{'-'*80}")

    build_balanced_split(
        files=test_files,
        labels=test_labels,
        output_dir=output_dir,
        split_name='test',
        num_workers=num_workers
    )

    print("\n" + "=" * 80)
    print("SAT-only training dataset complete!")
    print(f"  Train: {len(sat_train_files)} SAT instances (better class balance)")
    print(f"  Test: {len(test_files)} balanced SAT+UNSAT")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Build SAT dataset from DIMACS files (Alternate-TRM style)")
    parser.add_argument("--sat_dir", type=str, help="Directory with SAT .cnf files (with solutions)")
    parser.add_argument("--unsat_dir", type=str, help="Directory with UNSAT .cnf files (no solutions)")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--mode", type=str, choices=['balanced', 'sat-only-train'], default='sat-only-train',
                        help="Dataset mode: 'balanced' (50/50 SAT/UNSAT everywhere) or 'sat-only-train' (SAT train 80%%, balanced test 20%%)")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Train ratio (default: 0.8 for 80/20 split)")
    parser.add_argument("--dev_ratio", type=float, default=0.1, help="Dev ratio (only used for 'balanced' mode)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of workers")

    args = parser.parse_args()

    if args.sat_dir and args.unsat_dir:
        if args.mode == 'balanced':
            # Balanced dataset mode (SAT + UNSAT everywhere)
            process_balanced_dataset(
                sat_dir=Path(args.sat_dir),
                unsat_dir=Path(args.unsat_dir),
                output_dir=Path(args.output_dir),
                train_ratio=args.train_ratio,
                dev_ratio=args.dev_ratio,
                seed=args.seed,
                num_workers=args.num_workers
            )
        elif args.mode == 'sat-only-train':
            # SAT-only training with balanced test set (recommended)
            process_sat_only_train(
                sat_dir=Path(args.sat_dir),
                unsat_dir=Path(args.unsat_dir),
                output_dir=Path(args.output_dir),
                train_ratio=args.train_ratio,
                seed=args.seed,
                num_workers=args.num_workers
            )
    else:
        raise ValueError("Please provide both --sat_dir and --unsat_dir for dataset creation")


if __name__ == "__main__":
    main()
