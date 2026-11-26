
# RL Trading Arena

## Project Overview

This project implements Reinforcement Learning algorithms
for a simulated stock trading environment.

The project consists of two phases:

1. Multi-Armed Bandits
2. Tabular Reinforcement Learning

## Algorithms Implemented

### Phase 1
- Sliding-Window Upper Confidence Bound (SW-UCB)

### Phase 2
- Q-Learning
- SARSA

## Technologies

- Python
- NumPy
- Matplotlib
- Pandas
- Git and GitHub

## Installation

Clone the repository:

git clone https://github.com/YOUR_USERNAME/RL-Trading-Arena.git

Navigate into the project:

cd RL-Trading-Arena

Create a virtual environment:

python -m venv .venv

Activate it:

.venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

## Running the Project

Phase 1:

python test_locally.py agent_bandit.py bandit

Q-Learning:

python test_locally.py agent_qlearning.py mdp

SARSA:

python test_locally.py agent_sarsa.py mdp

Run experiments:

python run_experiments.py

Generate learning curves:

python learning_curves.py

Generate comparison graphs:

python generate_graphs.py

## Project Structure

- agent_bandit.py: Bandit implementation
- agent_qlearning.py: Q-learning implementation
- agent_sarsa.py: SARSA implementation
- trading_env.py: Trading environment
- bandit_env.py: Bandit environment
- eval_harness.py: Evaluation framework
- experiments/: Experimental results
- outputs/: Generated graphs

## Author

Your Name

Information Technology Undergraduate
