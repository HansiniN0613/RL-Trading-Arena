
import numpy as np
from agent_base import MDPAgent


class Agent(MDPAgent):

    def __init__(
        self,
        n_states,
        n_actions,
        alpha=0.12,
        gamma=0.97,
        epsilon=0.40,
        min_epsilon=0.05,
        epsilon_decay=0.985
    ):

        super().__init__(n_states, n_actions)

        self.Q = np.zeros((n_states, n_actions))

        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng()

        self.training_episode = 0
        self.evaluation_mode = False

        # Cache the next action for SARSA
        self.pending_state = None
        self.pending_action = None

    def act(self, state):

        # Reuse the action selected during the previous update
        if (
            self.pending_state == state
            and self.pending_action is not None
        ):

            action = self.pending_action

            self.pending_state = None
            self.pending_action = None

            return int(action)

        return self._choose_action(state)

    def _choose_action(self, state):

        if (
            not self.evaluation_mode
            and self.rng.random() < self.epsilon
        ):

            return int(
                self.rng.integers(self.n_actions)
            )

        return int(np.argmax(self.Q[state]))

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        current_value = self.Q[state, action]

        if done:

            target = reward

        else:

            # Select the actual next action
            next_action = self._choose_action(next_state)

            # SARSA uses Q(next_state, next_action)
            next_value = self.Q[
                next_state,
                next_action
            ]

            target = (
                reward
                + self.gamma * next_value
            )

            # Store the action for the next act() call
            self.pending_state = next_state
            self.pending_action = next_action

        # SARSA update
        self.Q[state, action] += (
            self.alpha
            * (target - current_value)
        )

    def start_episode(self):

        self.training_episode += 1

        self.epsilon = max(
            self.min_epsilon,
            self.initial_epsilon
            * (
                self.epsilon_decay
                ** self.training_episode
            )
        )

        # Clear any old cached action
        self.pending_state = None
        self.pending_action = None

    def set_eval_mode(self, is_eval):

        self.evaluation_mode = is_eval

        if is_eval:
            self.epsilon = 0.0

        self.pending_state = None
        self.pending_action = None
