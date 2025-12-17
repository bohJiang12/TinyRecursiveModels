#!/bin/bash
# Configuration for SAT cycles sweep experiments
# Edit these variables before running experiments

# =============================================================================
# PATHS - CONFIGURE THESE BEFORE RUNNING
# =============================================================================

# Base directory for checkpoints (each experiment gets a subdirectory)
# Example: /localcache/username/trm/checkpoints
export CHECKPOINT_BASE="/localcache/bohanjiang/trm/checkpoints"

# Project directory (where TinyRecursiveModels is located)
export PROJECT_DIR="/home/bohanjiang/repos/TinyRecursiveModels"

# =============================================================================
# EXPERIMENT MATRIX
# =============================================================================

# H_cycles values to test (high-level reasoning iterations)
export H_CYCLES_VALUES="2 3 4"

# L_cycles values to test (low-level processing iterations per H-cycle)
export L_CYCLES_VALUES="4 6 8"

# =============================================================================
# TRAINING SETTINGS
# =============================================================================

# Number of GPUs for distributed training
export NUM_GPUS=2

# Hydra config name (without .yaml extension)
export CONFIG_NAME="cfg_sat_pretrain"

# WandB project name for logging
export PROJECT_NAME="sat-cycles-sweep"

# =============================================================================
# RESULT PATHS
# =============================================================================

# Pattern to find result files within checkpoint directories
export RESULT_PATTERN="evaluator_SAT_step_*/submission.json"
