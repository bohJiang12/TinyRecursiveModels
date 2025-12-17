"""
SAT Dataset for TinyRecursiveModels

Loads preprocessed NumPy arrays created by dataset/build_sat_dataset.py
"""
from pathlib import Path
from typing import List, Dict, Any
import json

import numpy as np
import torch
from torch.utils.data import IterableDataset
from pydantic import BaseModel

from dataset.common import PuzzleDatasetMetadata
from models.losses import IGNORE_LABEL_ID


class SatDatasetConfig(BaseModel):
    """Configuration for SAT dataset loading."""
    seed: int
    dataset_paths: List[str]
    rank: int = 0
    num_replicas: int = 1
    test_set_mode: bool = False
    epochs_per_iter: int = 1
    global_batch_size: int = 256


class SatDataset(IterableDataset):
    """
    SAT Dataset for TRM training.

    Loads preprocessed CNF formulas and solutions from NumPy arrays.
    Yields batches in the format expected by pretrain.py: (set_name, batch, batch_size)
    """

    def __init__(self, config: SatDatasetConfig, split: str = "train"):
        """
        Initialize SAT dataset.

        Args:
            config: Dataset configuration
            split: Dataset split ("train" or "test")
        """
        super().__init__()
        self.config = config
        self.split = split
        self.rank = config.rank
        self.num_replicas = config.num_replicas
        self.test_set_mode = config.test_set_mode
        self.epochs_per_iter = config.epochs_per_iter
        self.global_batch_size = config.global_batch_size
        self.batch_size = config.global_batch_size // config.num_replicas

        # Load data from all specified paths
        self.data = self._load_data()
        self.metadata = self._load_metadata()

        # Set up random state for shuffling
        self.rng = np.random.RandomState(config.seed + self.rank)

    def _load_data(self) -> Dict[str, np.ndarray]:
        """Load all NumPy arrays from dataset paths."""
        data = {
            "inputs": [],
            "labels": [],
            "puzzle_identifiers": [],
            "puzzle_indices": [],
            "group_indices": []
        }

        for dataset_path in self.config.dataset_paths:
            split_dir = Path(dataset_path) / self.split

            if not split_dir.exists():
                raise ValueError(f"Dataset directory not found: {split_dir}")

            # Load arrays
            data["inputs"].append(np.load(split_dir / "all__inputs.npy"))
            data["labels"].append(np.load(split_dir / "all__labels.npy"))
            data["puzzle_identifiers"].append(np.load(split_dir / "all__puzzle_identifiers.npy"))
            data["puzzle_indices"].append(np.load(split_dir / "all__puzzle_indices.npy"))
            data["group_indices"].append(np.load(split_dir / "all__group_indices.npy"))

        # Concatenate if multiple paths
        return {k: np.concatenate(v) if len(v) > 1 else v[0] for k, v in data.items()}

    def _load_metadata(self) -> PuzzleDatasetMetadata:
        """Load metadata from first dataset path."""
        dataset_path = Path(self.config.dataset_paths[0]) / self.split
        metadata_file = dataset_path / "dataset.json"

        if not metadata_file.exists():
            raise ValueError(f"Metadata file not found: {metadata_file}")

        with open(metadata_file, "r") as f:
            metadata_dict = json.load(f)

        return PuzzleDatasetMetadata(**metadata_dict)

    def _iter_batches(self):
        """
        Iterate over batches.

        Yields batches in the format: (set_name, batch_dict, global_batch_size)
        """
        num_groups = len(self.data["group_indices"]) - 1

        # For test mode, don't shuffle; for train mode, shuffle
        if self.test_set_mode:
            group_order = np.arange(num_groups)
        else:
            group_order = self.rng.permutation(num_groups)

        # Collect examples for batching
        batch_examples = []

        for epoch in range(self.epochs_per_iter):
            # Re-shuffle for each epoch if in train mode
            if epoch > 0 and not self.test_set_mode:
                group_order = self.rng.permutation(num_groups)

            for group_idx in group_order:
                # Get example indices for this group
                start_idx = self.data["group_indices"][group_idx]
                end_idx = self.data["group_indices"][group_idx + 1]

                # For SAT, each group has exactly 1 example (no few-shot learning)
                for example_idx in range(start_idx, end_idx):
                    # Shard across replicas (for distributed training)
                    if example_idx % self.num_replicas != self.rank:
                        continue

                    # Add example to batch
                    batch_examples.append({
                        "inputs": self.data["inputs"][example_idx],
                        "labels": self.data["labels"][example_idx],
                        "puzzle_identifiers": self.data["puzzle_identifiers"][example_idx]
                    })

                    # Yield batch when full
                    if len(batch_examples) >= self.batch_size:
                        yield self._create_batch(batch_examples)
                        batch_examples = []

            # Yield remaining examples as final batch
            if len(batch_examples) > 0:
                yield self._create_batch(batch_examples)
                batch_examples = []

    def _create_batch(self, examples: List[Dict[str, Any]]) -> tuple:
        """
        Create a batch from list of examples.

        Args:
            examples: List of example dictionaries

        Returns:
            Tuple of (set_name, batch_dict, global_batch_size)
        """
        # Stack examples into batch
        batch = {
            "inputs": torch.from_numpy(np.stack([ex["inputs"] for ex in examples])),
            "labels": torch.from_numpy(np.stack([ex["labels"] for ex in examples])),
            "puzzle_identifiers": torch.from_numpy(np.array([ex["puzzle_identifiers"] for ex in examples]))
        }

        # Pad batch to batch_size if needed (for consistent batch size)
        current_size = len(examples)
        if current_size < self.batch_size:
            pad_size = self.batch_size - current_size
            # Create padding tensors with proper values
            pad_inputs = torch.full(
                (pad_size, batch["inputs"].shape[1]),
                self.metadata.pad_id,  # 0
                dtype=batch["inputs"].dtype
            )
            pad_labels = torch.full(
                (pad_size, batch["labels"].shape[1]),
                IGNORE_LABEL_ID,  # -100
                dtype=batch["labels"].dtype
            )
            pad_identifiers = torch.full(
                (pad_size,),
                self.metadata.blank_identifier_id,  # 0
                dtype=batch["puzzle_identifiers"].dtype
            )

            batch["inputs"] = torch.cat([batch["inputs"], pad_inputs])
            batch["labels"] = torch.cat([batch["labels"], pad_labels])
            batch["puzzle_identifiers"] = torch.cat([batch["puzzle_identifiers"], pad_identifiers])

        # Return in expected format: (set_name, batch, global_batch_size)
        set_name = "all"  # From metadata.sets
        return set_name, batch, self.global_batch_size

    def __iter__(self):
        """Iterate over dataset, yielding batches."""
        return self._iter_batches()

    def __len__(self) -> int:
        """Return number of examples (for current rank)."""
        num_examples = len(self.data["puzzle_indices"]) - 1
        # Account for sharding across replicas
        return (num_examples + self.num_replicas - 1 - self.rank) // self.num_replicas
