
import numpy as np
import matplotlib.pyplot as plt

from trading_env import TradingEnv
from agent_qlearning import Agent as QLearningAgent
from agent_sarsa import Agent as SARSAAgent


def train_agent(agent_class, name):

    env = TradingEnv(episode_length=60)

    agent = agent_class(
        TradingEnv.N_STATES,
        TradingEnv.N_ACTIONS
    )

    episode_returns = []
    portfolio_values = []

    for episode in range(300):

        state = env.reset(seed=episode)

        agent.start_episode()

        done = False

        while not done:

            action = agent.act(state)

            next_state, reward, done, info = env.step(action)

            agent.update(
                state,
                action,
                reward,
                next_state,
                done
            )

            state = next_state

        episode_returns.append(
            env.portfolio_value - 1.0
        )

        portfolio_values.append(
            env.portfolio_value
        )

        if (episode + 1) % 50 == 0:
            print(
                name,
                "Episode:",
                episode + 1,
                "Return:",
                round(episode_returns[-1], 4)
            )

    return episode_returns, portfolio_values


# Train both algorithms
q_returns, q_values = train_agent(
    QLearningAgent,
    "Q-Learning"
)

sarsa_returns, sarsa_values = train_agent(
    SARSAAgent,
    "SARSA"
)


# Plot episode returns
plt.figure(figsize=(11, 6))

plt.plot(
    q_returns,
    alpha=0.3,
    label="Q-Learning"
)

plt.plot(
    sarsa_returns,
    alpha=0.3,
    label="SARSA"
)

# Smoothed learning curves
window = 20

if len(q_returns) >= window:

    q_smooth = np.convolve(
        q_returns,
        np.ones(window) / window,
        mode="valid"
    )

    sarsa_smooth = np.convolve(
        sarsa_returns,
        np.ones(window) / window,
        mode="valid"
    )

    plt.plot(
        range(window - 1, len(q_returns)),
        q_smooth,
        linewidth=2,
        label="Q-Learning (20-episode average)"
    )

    plt.plot(
        range(window - 1, len(sarsa_returns)),
        sarsa_smooth,
        linewidth=2,
        label="SARSA (20-episode average)"
    )


plt.xlabel("Training Episode")
plt.ylabel("Episode Return")

plt.title("Q-Learning vs SARSA Learning Curves")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "outputs/learning_curves.png",
    dpi=300
)

plt.close()


print("Learning curves generated.")
