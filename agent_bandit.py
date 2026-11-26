
import numpy as np
from collections import deque
from agent_base import BanditAgent


class Agent(BanditAgent):

    def __init__(
        self,
        n_arms,
        window_size=50,
        exploration=1.2
    ):
        super().__init__(n_arms)

        self.window_size = window_size
        self.exploration = exploration

        # Store recent rewards separately for each arm
        self.recent_rewards = [
            deque(maxlen=window_size)
            for _ in range(n_arms)
        ]

        self.total_pulls = 0

        # Random number generator
        self.rng = np.random.default_rng()

    def select_arm(self):

        self.total_pulls += 1

        # Initially try every arm
        for arm in range(self.n_arms):
            if len(self.recent_rewards[arm]) == 0:
                return arm

        scores = []

        # Calculate UCB score for each arm
        for arm in range(self.n_arms):

            rewards = self.recent_rewards[arm]

            average_reward = np.mean(rewards)

            count = len(rewards)

            exploration_bonus = (
                self.exploration
                * np.sqrt(
                    np.log(self.total_pulls + 1)
                    / count
                )
            )

            ucb_score = average_reward + exploration_bonus

            scores.append(ucb_score)

        # Select arm with highest UCB score
        return int(np.argmax(scores))

    def update(self, arm, reward):

        # Store the latest reward
        self.recent_rewards[arm].append(float(reward))
