
import pandas as pd
import matplotlib.pyplot as plt


# Read experimental results
data = pd.read_csv(
    "experiments/mdp_experiment_results.csv"
)


# Separate Q-learning and SARSA
q_data = data[
    data["Algorithm"] == "Q-Learning"
]

sarsa_data = data[
    data["Algorithm"] == "SARSA"
]


# Graph 1: Q-learning vs SARSA scores
plt.figure(figsize=(9, 5))

plt.plot(
    q_data["Experiment"],
    q_data["Score"],
    marker="o",
    label="Q-Learning"
)

plt.plot(
    sarsa_data["Experiment"],
    sarsa_data["Score"],
    marker="s",
    label="SARSA"
)

plt.xlabel("Experiment Number")
plt.ylabel("Risk-Adjusted Score")
plt.title("Q-Learning vs SARSA Performance")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "outputs/qlearning_vs_sarsa.png",
    dpi=300
)

plt.close()


# Graph 2: Mean return comparison
plt.figure(figsize=(9, 5))

plt.bar(
    ["Q-Learning", "SARSA"],
    [
        q_data["Mean_Return"].mean(),
        sarsa_data["Mean_Return"].mean()
    ]
)

plt.ylabel("Mean Return")
plt.title("Average Return Comparison")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "outputs/mean_return_comparison.png",
    dpi=300
)

plt.close()


# Graph 3: Drawdown comparison
plt.figure(figsize=(9, 5))

plt.bar(
    ["Q-Learning", "SARSA"],
    [
        q_data["Mean_Drawdown"].mean(),
        sarsa_data["Mean_Drawdown"].mean()
    ]
)

plt.ylabel("Mean Maximum Drawdown")
plt.title("Risk Comparison")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "outputs/drawdown_comparison.png",
    dpi=300
)

plt.close()


print("All graphs generated successfully.")
