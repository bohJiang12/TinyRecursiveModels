#!/bin/bash

# --- Configuration ---
# File extension pattern
FILE_PATTERN="*.cnf"

# --- Argument Check ---
if [ -z "$1" ]; then
    echo "Usage: $0 <target_directory>"
    echo "This script runs 'varisat' on all .cnf files and appends the 'v' (solution) line to the original file."
    exit 1
fi

# Target directory is the first script argument
TARGET_DIR="$1"

# Check if the provided argument is a valid directory
if [ ! -d "$TARGET_DIR" ]; then
    echo "Error: Directory '$TARGET_DIR' not found or is not a directory."
    exit 1
fi

# Check for varisat
if ! command -v varisat &> /dev/null
then
    echo "Error: 'varisat' command not found. Please ensure it is installed and in your PATH."
    exit 1
fi

echo "Starting 'varisat' solution extraction and appending in: ${TARGET_DIR}"
echo "--------------------------------------------------------"

# Use 'find' to locate all target files recursively, using -print0 for safety
find "$TARGET_DIR" -type f -name "$FILE_PATTERN" -print0 | while IFS= read -r -d $'\0' cnf_file; do

    echo -n "Processing: $cnf_file ... "

    # 1. Run varisat and capture the output.
    # We use a temporary file to store the solver's output.
    solver_output=$(varisat "$cnf_file")

    # 2. Extract the solution line (the one starting with 'v ').
    # 'grep' finds the solution line.
    solution_line=$(echo "$solver_output" | grep "^v ")

    # 3. Check the satisfiability status and append the line if SATISFIABLE.
    # 'grep' checks for the 's SATISFIABLE' line.
    if echo "$solver_output" | grep -q "^s SATISFIABLE"; then

        if [ -n "$solution_line" ]; then

            # Append the extracted solution line to the original .cnf file.
            # We add a newline for separation before the solution.
            echo "" >> "$cnf_file"
            echo "$solution_line" >> "$cnf_file"
            echo "SAT (Solution appended)"

        else
            # This should not happen if the file is SAT, but is a safety check
            echo "ERROR: SAT but no 'v' line found."
        fi

    elif echo "$solver_output" | grep -q "^s UNSATISFIABLE"; then

        # If the formula is UNSAT, we append a status line instead of a solution.
        # This is useful for knowing the formula's status for the TRM task.
        echo "" >> "$cnf_file"
        echo "c Status: UNSATISFIABLE" >> "$cnf_file"
        echo "UNSAT (Status appended)"

    else
        echo "WARNING: Unknown varisat output status."
    fi

done

echo "--------------------------------------------------------"
echo "Operation complete. All .cnf files have been updated with solver results."
