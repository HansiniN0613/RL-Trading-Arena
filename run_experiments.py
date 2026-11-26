
import csv

from eval_harness import run_mdp_eval
from agent_qlearning import Agent as QLearningAgent
from agent_sarsa import Agent as SARSAAgent


experiments = [

    ("Q-Learning", QLearningAgent, 0.04, 0.90, 0.30, 0.03),
    ("Q-Learning", QLearningAgent, 0.05, 0.90, 0.30, 0.03),
    ("Q-Learning", QLearningAgent, 0.08, 0.92, 0.33, 0.03),
    ("Q-Learning", QLearningAgent, 0.10, 0.95, 0.35, 0.03),
    ("Q-Learning", QLearningAgent, 0.12, 0.97, 0.40, 0.05),

    ("SARSA", SARSAAgent, 0.04, 0.90, 0.30, 0.03),
    ("SARSA", SARSAAgent, 0.05, 0.90, 0.30, 0.03),
    ("SARSA", SARSAAgent, 0.08, 0.92, 0.33, 0.03),
    ("SARSA", SARSAAgent, 0.10, 0.95, 0.35, 0.03),
    ("SARSA", SARSAAgent, 0.12, 0.97, 0.40, 0.05),

]


results = []

for index, experiment in enumerate(experiments, start=1):

    name, agent_class, alpha, gamma, epsilon, min_epsilon = experiment

    print("\nRunning experiment:", index, name)

    result = run_mdp_eval(
        agent_class,
        agent_kwargs={
            "alpha": alpha,
            "gamma": gamma,
            "epsilon": epsilon,
            "min_epsilon": min_epsilon
        }
    )

    row = {
        "Algorithm": name,
        "Experiment": index,
        "Alpha": alpha,
        "Gamma": gamma,
        "Epsilon": epsilon,
        "Min_Epsilon": min_epsilon,
        "Mean_Return": result["mean_return"],
        "Mean_Drawdown": result["mean_max_drawdown"],
        "Score": result["score"]
    }

    results.append(row)

    print("Mean Return:", result["mean_return"])
    print("Mean Drawdown:", result["mean_max_drawdown"])
    print("Final Score:", result["score"])


with open(
    "experiments/mdp_experiment_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


print("\nAll experiments completed.")
