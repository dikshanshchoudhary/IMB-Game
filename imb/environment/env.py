"""Gymnasium-compatible two-agent abstract pursuit-evasion environment."""

from typing import Any

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from .actions import AttackerAction, DefenderAction
from .config import IMBConfig
from .rewards import RewardConfig, terminal_rewards
from .state import WorldState
from .topology import generate_topology


class IMBEnv(gym.Env[dict[str, np.ndarray], dict[str, int]]):
    """Abstract attacker-defender environment with local, partial observations."""

    metadata = {"render_modes": []}

    def __init__(self, config: IMBConfig | None = None, reward_config: RewardConfig | None = None) -> None:
        self.config = config or IMBConfig()
        self.reward_config = reward_config or RewardConfig()
        self.possible_agents = ("attacker", "defender")
        self.agents = list(self.possible_agents)
        self.action_space = {"attacker": spaces.Discrete(3), "defender": spaces.Discrete(3)}
        obs_size = self.config.num_nodes + 5
        self.observation_space = {agent: spaces.Box(0.0, 1.0, (obs_size,), dtype=np.float32) for agent in self.possible_agents}
        self.np_random = np.random.default_rng(self.config.seed)
        self.graph: nx.Graph = nx.Graph()
        self.node_info = {}
        self.state = WorldState(0, 0, 0)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        self.np_random = np.random.default_rng(seed if seed is not None else self.config.seed)
        self.graph, self.node_info = generate_topology(self.config.num_nodes, self.config.edge_probability, self.np_random)
        target = next(node for node, info in self.node_info.items() if info.target)
        self.state = WorldState(0, self.config.num_nodes - 1, target, attacker_budget=self.config.initial_budget, defender_budget=self.config.monitoring_budget)
        if self.state.attacker_node == target:
            self.state.attacker_node = (target + 1) % self.config.num_nodes
        self.agents = list(self.possible_agents)
        return self._observations(), {"seed": seed if seed is not None else self.config.seed, "target_node": target}

    def step(self, actions: dict[str, int]) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, bool], dict[str, bool], dict[str, dict[str, Any]]]:
        if set(actions) != set(self.possible_agents):
            raise ValueError("actions must contain attacker and defender")
        if not all(self.action_space[a].contains(action) for a, action in actions.items()):
            raise ValueError("invalid action")
        previous_distance = nx.shortest_path_length(self.graph, self.state.attacker_node, self.state.target_node)
        self._move_attacker(AttackerAction(actions["attacker"]))
        self._defend(DefenderAction(actions["defender"]))
        self.state.step_count += 1
        self._resolve_detection()
        outcome = self._outcome()
        terminated = outcome is not None
        truncated = self.state.step_count >= self.config.max_steps and not terminated
        attacker_reward = 0.0
        defender_reward = 0.0
        if self.state.detected:
            attacker_reward += self.reward_config.attacker_detection
            defender_reward += self.reward_config.defender_detection
        new_distance = nx.shortest_path_length(self.graph, self.state.attacker_node, self.state.target_node)
        attacker_reward += (previous_distance - new_distance) * self.reward_config.attacker_progress
        if terminated:
            attacker_reward, defender_reward = terminal_rewards(outcome or "timeout", self.reward_config)
        if truncated:
            outcome = "timeout"
        info = {agent: {"outcome": outcome, "step": self.state.step_count} for agent in self.possible_agents}
        return self._observations(), {"attacker": attacker_reward, "defender": defender_reward}, {a: terminated for a in self.possible_agents}, {a: truncated for a in self.possible_agents}, info

    def _move_attacker(self, action: AttackerAction) -> None:
        if action is AttackerAction.WAIT or self.state.attacker_budget <= 0:
            return
        neighbors = list(self.graph.neighbors(self.state.attacker_node))
        if not neighbors:
            return
        if action is AttackerAction.APPROACH_TARGET:
            next_node = min(neighbors, key=lambda node: nx.shortest_path_length(self.graph, node, self.state.target_node))
        else:
            next_node = int(self.np_random.choice(neighbors))
        self.state.attacker_node = next_node
        self.state.attacker_budget -= 1

    def _defend(self, action: DefenderAction) -> None:
        if action is DefenderAction.MONITOR and self.state.defender_budget > 0:
            self.state.defender_budget -= 1
            if self.np_random.random() < self.config.alert_probability:
                self.state.detected = True
        elif action is DefenderAction.CONTAIN and self.state.detected and self.state.defender_budget > 0:
            self.state.defender_budget -= 1
            self.state.contained = True

    def _resolve_detection(self) -> None:
        if self.state.attacker_node == self.state.target_node:
            self.state.detected = True

    def _outcome(self) -> str | None:
        if self.state.contained:
            return "defender_contained"
        if self.state.attacker_node == self.state.target_node:
            return "attacker_success"
        return None

    def _observations(self) -> dict[str, np.ndarray]:
        def local_nodes(center: int) -> set[int]:
            return set(nx.single_source_shortest_path_length(self.graph, center, self.config.observation_radius))
        attacker_visible = local_nodes(self.state.attacker_node)
        defender_visible = local_nodes(self.state.defender_node)
        attacker = np.zeros(self.config.num_nodes + 5, dtype=np.float32)
        defender = np.zeros_like(attacker)
        attacker[list(attacker_visible)] = 1.0
        defender[list(defender_visible)] = 1.0
        attacker[-5:] = [self.state.attacker_budget / max(1, self.config.initial_budget), self.state.step_count / self.config.max_steps, float(self.state.detected), 0.0, 1.0]
        defender[-5:] = [self.state.defender_budget / max(1, self.config.monitoring_budget), self.state.step_count / self.config.max_steps, float(self.state.detected), float(self.state.contained), 1.0]
        return {"attacker": attacker, "defender": defender}

