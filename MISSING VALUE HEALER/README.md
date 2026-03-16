# Mean-Reversion Data Healer

This tool reconstructs missing sensor values using a Mean-Reversion algorithm.

Formula used:

x̂t = μ(t−5...t−1) + (0.2 × σglobal)

## Installation

pip install pandas numpy matplotlib

## Usage

import missing_value_healer

missing_value_healer.reconstruct_dataset("dataset.csv")

## Output

• Reconstructed dataset
• Comparison graph