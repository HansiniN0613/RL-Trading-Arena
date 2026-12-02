
import numpy as np
from agent_base import MDPAgent


class Agent(MDPAgent):

    def __init__(
        self,
        n_states,
        n_actions,
        alpha=0.05,
        gamma=0.90,
        epsilon=0.30,
        min_epsilon=0.03,
        epsilon_decay=0.985
    ):

        super().__init__(n_states, n_actions)

        # Q-table
        self.Q = np.zeros((n_states, n_actions))

        # Learning parameters
        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng()

        self.training_episode = 0
        self.evaluation_mode = False

    def act(self, state):

        # Exploration
        if (
            not self.evaluation_mode
            and self.rng.random() < self.epsilon
        ):

            return int(
                self.rng.integers(self.n_actions)
            )

        # Exploitation
        return int(np.argmax(self.Q[state]))

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        # Current Q-value
        current_value = self.Q[state, action]

        # Calculate target
        if done:

            target = reward

        else:

            best_future_value = np.max(
                self.Q[next_state]
            )

            target = (
                reward
                + self.gamma * best_future_value
            )

        # Q-learning update
        self.Q[state, action] += (
            self.alpha
            * (target - current_value)
        )

    def start_episode(self):

        # Gradually reduce exploration
        self.training_episode += 1

        self.epsilon = max(
            self.min_epsilon,
            self.initial_epsilon
            * (
                self.epsilon_decay
                ** self.training_episode
            )
        )

    def set_eval_mode(self, is_eval):

        self.evaluation_mode = is_eval

        if is_eval:
            self.epsilon = 0.0
