import collections
import functools
import os
import platform
import socket
import subprocess
import time
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from footsiesgym import tensors
from footsiesgym.footsies.typing import ActionType, AgentID, ObsType

from ..binary_manager import get_binary_manager
from . import encoder
from .game import constants


def merge_config(config: dict | None, overrides: dict) -> dict:
    """``config`` with ``overrides`` (keyword arguments) added: the two are
    equivalent ways to set a key, and setting one to two values is an error."""
    merged = dict(config or {})
    for key, value in overrides.items():
        if key in merged and merged[key] != value:
            raise ValueError(
                f"{key!r} is set twice: {merged[key]!r} in the config and "
                f"{value!r} as a keyword argument"
            )
        merged[key] = value
    return merged


class FootsiesEnv(ParallelEnv):
    """PettingZoo ParallelEnv for the FOOTSIES fighting game.

    Supports two modes selected by config["num_envs"]:
      - Single-env (num_envs=1, default): Uses FootsiesGameService,
        scalar state, deque-based action delay. Standard PettingZoo API
        returning scalars/1-D arrays per agent.
      - Vectorized (num_envs>1): Uses VectorizedFootsiesService,
        numpy array state, circular-buffer action delay. Returns
        batched arrays of shape (num_envs, ...) per agent key.

    Every setting is a config key, and can equally be passed as a keyword
    argument (``FootsiesEnv(config, num_envs=64)``). Besides the game settings:
      - ``backend``: "grpc" (default), the Unity game server; or "c", the
        bit-identical C port in footsiesgym.c (no binaries needed; a C
        compiler builds it on first use, nvcc for the GPU). Both modes above.
      - ``device`` ("c" backend): "cpu" (default; SIMD + OpenMP over
        ``num_threads`` threads) or "cuda" / "cuda:N" (one kernel per step;
        observations and rewards stay on the GPU).
      - ``tensor_type``: the arrays returned, "numpy" (default), "torch" or
        "jax", on ``device``. Actions may be any of the three.
    """

    metadata = {"render_modes": ["human"], "name": "footsies_v0"}
    possible_agents: list[AgentID] = ["p1", "p2"]
    LINUX_ZIP_PATH_HEADLESS = "binaries/footsies_linux_headless_9c6b36f.zip"
    LINUX_ZIP_PATH_WINDOWED = "binaries/footsies_linux_windowed_9c6b36f.zip"
    SPECIAL_CHARGE_FRAMES = 60

    def __init__(
        self,
        config: dict[Any, Any] = None,
        render_mode: str | None = None,
        **kwargs: Any,
    ):
        super().__init__()
        if render_mode is not None:
            raise ValueError(
                "FootsiesEnv does not support render_mode. "
                "For visual rendering, set headless=False in the "
                "env config or manually launch the windowed binaries."
            )
        self.render_mode = render_mode

        config = merge_config(config, kwargs)
        self.config = config

        # ── Shared config ──────────────────────────────────────
        self.num_envs: int = config.get("num_envs", 1)
        backend = config.get("backend", "grpc")
        if backend == "jax":
            raise ValueError(
                "backend='jax' was removed; use backend='c' (the same game, "
                "bit for bit), with tensor_type='jax' for JAX arrays. The JAX "
                "port is on the archive/jax-replica branch."
            )
        if backend not in ("grpc", "c"):
            raise ValueError(f"Unknown backend {backend!r}, expected 'grpc' or 'c'.")
        self.backend = backend
        self.device: str = config.get("device", "cpu")
        if backend == "grpc" and self.device != "cpu":
            raise ValueError("device only applies to backend='c'")
        if backend == "c" and not config.get("headless", True):
            raise ValueError(
                "headless=False needs backend='grpc': only the Unity backend renders"
            )
        self.tensor_type: str = tensors.check_tensor_type(
            config.get("tensor_type", "numpy")
        )
        self.vectorized: bool = self.num_envs > 1

        self.return_fight_state_in_infos = config.get(
            "return_fight_state_in_infos", False
        )
        self.use_build_encoding = config.get("use_build_encoding", False)
        self.agents: list[AgentID] = ["p1", "p2"]
        self.possible_agents: list[AgentID] = self.agents.copy()
        self.win_reward_scaling_coeff = config.get("win_reward_scaling_coeff", 1.0)
        self.guard_break_reward_value = config.get("guard_break_reward", 0.0)
        self.use_reward_budget = config.get("use_reward_budget", False)
        assert self.guard_break_reward_value * 3 < self.win_reward_scaling_coeff, (
            "Guard break reward total must be less than the win "
            "reward (guard break reward * 3 < win reward)"
        )

        self._action_spaces: dict[AgentID, spaces.Discrete] = self._build_action_spaces(
            use_special_charge_action=config.get("use_special_charge_action", False)
        )

        self.num_actions: int = len(
            [
                constants.EnvActions.NONE,
                constants.EnvActions.BACK,
                constants.EnvActions.FORWARD,
                constants.EnvActions.ATTACK,
                constants.EnvActions.BACK_ATTACK,
                constants.EnvActions.FORWARD_ATTACK,
                constants.EnvActions.SPECIAL_CHARGE,
                constants.EnvActions.FORWARD_SPECIAL_CHARGE,
                constants.EnvActions.BACK_SPECIAL_CHARGE,
            ]
        )

        self.evaluation = config.get("evaluation", False)
        self.max_t: int = config.get("max_t", 4000)
        self.frame_skip: int = config.get("frame_skip", 4)
        self.action_delay_frames: int = config.get("action_delay", 8)

        assert (
            self.action_delay_frames % self.frame_skip == 0
        ), "action_delay must be divisible by frame_skip"

        self.action_delay_steps: int = self.action_delay_frames // self.frame_skip

        port = config.get("port", None)
        self.headless = config.get("headless", True)
        if port is None and backend == "grpc":
            import portpicker

            port = portpicker.pick_unused_port()

        self.server_process = None
        self._reset_called = False
        launch_binaries = config.get("launch_binaries", False)
        if launch_binaries and backend == "grpc":
            self._launch_binaries(port=port)

        # ── Mode-specific init ─────────────────────────────────
        if self.backend == "c":
            self._init_c(config)
        elif self.vectorized:
            self._init_vectorized(config, port)
        else:
            self._init_single(config, port)

    # ──────────────────────────────────────────────────────────
    # Init helpers
    # ──────────────────────────────────────────────────────────

    def _init_single(self, config, port):
        """Initialize single-env mode state."""
        self._encoder = encoder.FootsiesEncoder()
        from .game import footsies_game

        self.game = footsies_game.FootsiesGame(
            host=config.get("host", "localhost"),
            port=port,
        )
        self.t: int = 0
        self._action_queues: dict[AgentID, collections.deque[int]] = None
        self.prev_selected_actions: dict[AgentID, int] = {
            a: constants.EnvActions.NONE for a in self.agents
        }
        self.prev_executed_actions: dict[AgentID, int] = {
            a: constants.EnvActions.NONE for a in self.agents
        }
        self.reward_budget = {a: self.win_reward_scaling_coeff for a in self.agents}
        self._holding_special_charge = {
            "p1": False,
            "p2": False,
        }
        self.last_game_state = None
        self._reset_action_delay_queues()

    def _init_vectorized(self, config, port):
        """Initialize vectorized mode state."""
        N = self.num_envs
        K = self.action_delay_steps

        self._encoder = encoder.VectorizedEncoder(num_actions=self.num_actions)
        from .game import footsies_game

        self.vec_game = footsies_game.VectorizedFootsiesGame(
            host=config.get("host", "localhost"),
            port=port,
            num_envs=N,
        )
        self._initialized = False

        # Step counter per env
        self._t = np.zeros(N, dtype=np.int64)

        # Action delay circular buffer: (num_envs, 2, K)
        # axis 1: 0=p1, 1=p2
        self._action_queue = np.full(
            (N, 2, max(K, 1)),
            constants.EnvActions.NONE,
            dtype=np.int64,
        )
        self._queue_head = 0

        # Per-env per-agent state: (num_envs, 2)
        self._prev_selected = np.zeros((N, 2), dtype=np.int64)
        self._prev_executed = np.zeros((N, 2), dtype=np.int64)
        self._holding_special = np.zeros((N, 2), dtype=bool)
        self._reward_budget = np.full(
            (N, 2), self.win_reward_scaling_coeff, dtype=np.float64
        )

        # Guard health tracking for guard break rewards
        self._last_guard_health = np.zeros((N, 2), dtype=np.int64)

    # ──────────────────────────────────────────────────────────
    # PettingZoo API: spaces
    # ──────────────────────────────────────────────────────────

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: AgentID) -> spaces.Box:
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(encoder.FootsiesEncoder.observation_size,),
        )

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: AgentID) -> spaces.Discrete:
        return self._action_spaces[agent]

    @classmethod
    def get_action_space(cls, use_special_charge_action: bool = False):
        return cls._build_action_spaces(use_special_charge_action)

    @classmethod
    def _build_action_spaces(cls, use_special_charge_action: bool = False):
        available_actions = [
            constants.EnvActions.NONE,
            constants.EnvActions.BACK,
            constants.EnvActions.FORWARD,
            constants.EnvActions.ATTACK,
            constants.EnvActions.BACK_ATTACK,
            constants.EnvActions.FORWARD_ATTACK,
        ]
        if use_special_charge_action:
            available_actions.extend(
                [
                    constants.EnvActions.SPECIAL_CHARGE,
                    constants.EnvActions.FORWARD_SPECIAL_CHARGE,
                    constants.EnvActions.BACK_SPECIAL_CHARGE,
                ]
            )

        return {
            agent: spaces.Discrete(len(available_actions)) for agent in ["p1", "p2"]
        }

    # ──────────────────────────────────────────────────────────
    # PettingZoo API: reset / step (dispatch)
    # ──────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict[AgentID, ObsType], dict[AgentID, Any]]:
        self._reset_called = True
        if self.backend == "c":
            return self._reset_c(seed)
        if self.vectorized:
            obs, infos = self._reset_vectorized()
        else:
            obs, infos = self._reset_single()
        return tensors.convert(obs, self.tensor_type), infos

    def step(self, actions):
        assert self._reset_called, (
            "reset() must be called before step() after the environment "
            "is initialized."
        )
        if self.backend == "c":
            return self._step_c(actions)
        if self.vectorized:
            actions = {a: tensors.to_numpy(actions[a]) for a in self.possible_agents}
            out = self._step_vectorized(actions)
        else:
            actions = {a: int(actions[a]) for a in actions}
            out = self._step_single(actions)
        obs, rewards, terminateds, truncateds, infos = out
        convert = functools.partial(tensors.convert, tensor_type=self.tensor_type)
        return (
            convert(obs),
            convert(rewards),
            convert(terminateds),
            convert(truncateds),
            infos,
        )

    # ──────────────────────────────────────────────────────────
    # Single-env implementation
    # ──────────────────────────────────────────────────────────

    def _reset_action_delay_queues(self):
        self._action_queues = {
            agent_id: collections.deque(
                [constants.EnvActions.NONE] * self.action_delay_steps,
                maxlen=self.action_delay_steps,
            )
            for agent_id in self.agents
        }

    def _reset_single(self):
        self.agents = self.possible_agents.copy()
        self.t = 0
        self.game.reset_game()
        self.game.start_game()

        self._reset_action_delay_queues()
        self.prev_selected_actions = {a: constants.EnvActions.NONE for a in self.agents}
        self.prev_executed_actions = {a: constants.EnvActions.NONE for a in self.agents}
        self._holding_special_charge = {
            "p1": False,
            "p2": False,
        }
        self.reward_budget = {a: self.win_reward_scaling_coeff for a in self.agents}
        self._encoder.reset()

        self.last_game_state = self.game.get_state()
        observations = self._get_obs_single(
            self.last_game_state,
            self.prev_selected_actions,
            self._holding_special_charge,
        )
        return observations, self._get_infos_single()

    def _get_obs_single(self, game_state, prev_actions, holding):
        if self.use_build_encoding:
            raise NotImplementedError(
                "Build encoder has not yet integrated action delay! "
                "Please use the default Python encoder for now."
            )
        return self._encoder.encode(
            game_state,
            prev_actions,
            holding,
            self.num_actions,
        )

    def _step_single(self, actions):
        self.t += 1

        # Action delay
        actions_to_execute: dict[AgentID, ActionType] = {}
        if self.action_delay_frames == 0:
            actions_to_execute = actions.copy()
        else:
            for agent_id in self.agents:
                actions_to_execute[agent_id] = self._action_queues[agent_id].popleft()
                self._action_queues[agent_id].append(actions[agent_id])

        # Special charge toggle
        for agent_id in self.agents:
            action_is_special_charge = actions_to_execute[agent_id] in [
                constants.EnvActions.SPECIAL_CHARGE,
                constants.EnvActions.FORWARD_SPECIAL_CHARGE,
                constants.EnvActions.BACK_SPECIAL_CHARGE,
            ]

            if action_is_special_charge:
                self._holding_special_charge[agent_id] = (
                    not self._holding_special_charge[agent_id]
                )
                actions_to_execute[agent_id] = (
                    self._convert_special_charge_to_base_action(
                        actions_to_execute[agent_id]
                    )
                )

            if self._holding_special_charge[agent_id]:
                actions_to_execute[agent_id] = self._convert_to_charge_action(
                    actions_to_execute[agent_id]
                )

        p1_action = self.game.action_to_bits(actions_to_execute["p1"], is_player_1=True)
        p2_action = self.game.action_to_bits(
            actions_to_execute["p2"], is_player_1=False
        )

        game_state = self.game.step_n_frames(
            p1_action=p1_action,
            p2_action=p2_action,
            n_frames=self.frame_skip,
        )
        observations = self._get_obs_single(
            game_state,
            actions,
            self._holding_special_charge,
        )

        terminated = game_state.player1.is_dead or game_state.player2.is_dead

        rewards = {a_id: 0.0 for a_id in self.agents}
        if self.guard_break_reward_value != 0:
            p1_prev_gh = self.last_game_state.player1.guard_health
            p2_prev_gh = self.last_game_state.player2.guard_health
            p1_gh = game_state.player1.guard_health
            p2_gh = game_state.player2.guard_health

            if p2_gh < p2_prev_gh:
                if self.use_reward_budget:
                    self.reward_budget["p1"] -= self.guard_break_reward_value
                rewards["p1"] += self.guard_break_reward_value
                rewards["p2"] -= self.guard_break_reward_value
            if p1_gh < p1_prev_gh:
                if self.use_reward_budget:
                    self.reward_budget["p2"] -= self.guard_break_reward_value
                rewards["p2"] += self.guard_break_reward_value
                rewards["p1"] -= self.guard_break_reward_value

        opp_dead = {
            "p1": int(game_state.player2.is_dead),
            "p2": int(game_state.player1.is_dead),
        }
        for a_id, dead in opp_dead.items():
            other = "p2" if a_id == "p1" else "p1"
            rewards[a_id] += self.reward_budget[a_id] * dead
            rewards[other] -= self.reward_budget[a_id] * dead

        terminateds = {"p1": terminated, "p2": terminated}
        truncated = self.t >= self.max_t
        truncateds = {"p1": truncated, "p2": truncated}

        self.last_game_state = game_state
        self.prev_executed_actions = actions_to_execute
        self.prev_selected_actions = actions
        infos = self._get_infos_single()

        # PettingZoo convention: clear agents when episode ends
        if terminated or truncated:
            self.agents = []

        return observations, rewards, terminateds, truncateds, infos

    def _get_infos_single(self):
        infos = {agent: {} for agent in self.agents}
        if self.return_fight_state_in_infos:
            infos.update(self._get_fight_state_dicts())
        return infos

    def _get_fight_state_dicts(self):
        fight_state_dict = {"p1": {}, "p2": {}}
        p1_state = self.last_game_state.player1
        p2_state = self.last_game_state.player2

        dist_x = np.abs(p1_state.player_position_x - p2_state.player_position_x)

        for player, opp in zip(["p1", "p2"], [p2_state, p1_state]):
            fight_state_dict[player]["distance_x"] = dist_x
            fight_state_dict[player]["is_opponent_damage"] = (
                opp.current_action_id == constants.ActionID.DAMAGE
            )
            fight_state_dict[player]["is_opponent_guard_break"] = (
                opp.current_action_id == constants.ActionID.GUARD_BREAK
            )
            fight_state_dict[player]["is_opponent_blocking"] = (
                opp.current_action_id
                in [
                    constants.ActionID.GUARD_CROUCH,
                    constants.ActionID.GUARD_STAND,
                    constants.ActionID.GUARD_M,
                ]
            )
            fight_state_dict[player]["is_opponent_normal_attack"] = (
                opp.current_action_id
                in [
                    constants.ActionID.N_ATTACK,
                    constants.ActionID.B_ATTACK,
                ]
            )
            fight_state_dict[player]["is_opponent_special_attack"] = (
                opp.current_action_id
                in [
                    constants.ActionID.N_SPECIAL,
                    constants.ActionID.B_SPECIAL,
                ]
            )

        for player, state in zip(["p1", "p2"], [p1_state, p2_state]):
            fight_state_dict[player]["is_facing_right"] = state.is_face_right

        return fight_state_dict

    # ──────────────────────────────────────────────────────────
    # Vectorized implementation
    # ──────────────────────────────────────────────────────────

    def _reset_vectorized(self):
        N = self.num_envs

        if not self._initialized:
            self.vec_game.start_and_init()
            self._initialized = True

        raw = self.vec_game.batch_reset_all()

        # Server may need a moment after init; retry if empty
        for _ in range(10):
            if len(raw.p1_guard_health) == N:
                break
            time.sleep(0.5)
            raw = self.vec_game.batch_reset_all()
        else:
            raise RuntimeError(
                f"BatchResetAll returned {len(raw.p1_guard_health)} "
                f"envs, expected {N}"
            )

        # Reset all Python-side state
        self._t[:] = 0
        self._action_queue[:] = constants.EnvActions.NONE
        self._queue_head = 0
        self._prev_selected[:] = constants.EnvActions.NONE
        self._prev_executed[:] = constants.EnvActions.NONE
        self._holding_special[:] = False
        self._reward_budget[:] = self.win_reward_scaling_coeff

        # Store initial guard health
        self._last_guard_health[:, 0] = np.array(raw.p1_guard_health, dtype=np.int64)
        self._last_guard_health[:, 1] = np.array(raw.p2_guard_health, dtype=np.int64)

        obs = self._encoder.encode(
            raw,
            self._prev_selected[:, 0],
            self._prev_selected[:, 1],
            self._holding_special[:, 0],
            self._holding_special[:, 1],
        )

        infos = {"p1": {}, "p2": {}}
        return obs, infos

    def _step_vectorized(self, actions):
        """Vectorized step over all environments.

        Args:
            actions: dict with "p1" and "p2" keys, each an
                np.ndarray of shape (num_envs,) with int actions.
        """
        N = self.num_envs
        K = self.action_delay_steps

        p1_actions = np.asarray(actions["p1"], dtype=np.int64)
        p2_actions = np.asarray(actions["p2"], dtype=np.int64)
        # Stack to (N, 2) for uniform processing
        selected = np.stack([p1_actions, p2_actions], axis=1)

        self._t += 1

        # ── Action delay ──────────────────────────────────────
        if self.action_delay_frames == 0:
            to_execute = selected.copy()
        else:
            head = self._queue_head
            # Dequeue: read at head
            to_execute = self._action_queue[:, :, head].copy()
            # Enqueue: write current selection at head
            self._action_queue[:, :, head] = selected
            self._queue_head = (head + 1) % K

        # ── Special charge toggle ─────────────────────────────
        is_special = (
            (to_execute == constants.EnvActions.SPECIAL_CHARGE)
            | (to_execute == constants.EnvActions.FORWARD_SPECIAL_CHARGE)
            | (to_execute == constants.EnvActions.BACK_SPECIAL_CHARGE)
        )
        if is_special.any():
            # Toggle holding state
            self._holding_special[is_special] = ~self._holding_special[is_special]
            # Convert special charge actions to their base movement
            base = to_execute.copy()
            base[to_execute == constants.EnvActions.SPECIAL_CHARGE] = (
                constants.EnvActions.NONE
            )
            base[to_execute == constants.EnvActions.FORWARD_SPECIAL_CHARGE] = (
                constants.EnvActions.FORWARD
            )
            base[to_execute == constants.EnvActions.BACK_SPECIAL_CHARGE] = (
                constants.EnvActions.BACK
            )
            to_execute[is_special] = base[is_special]

        # Apply charge conversion for all held envs/agents
        held = self._holding_special
        if held.any():
            to_execute[held] = constants.CHARGE_ACTION_LUT[to_execute[held]]

        # ── Action-to-bits via LUT ────────────────────────────
        p1_bits = constants.P1_ENV_TO_BITS[to_execute[:, 0]]
        p2_bits = constants.P2_ENV_TO_BITS[to_execute[:, 1]]

        # ── gRPC step ─────────────────────────────────────────
        raw = self.vec_game.batch_step(p1_bits, p2_bits, self.frame_skip)

        # ── Encode observations ───────────────────────────────
        obs = self._encoder.encode(
            raw,
            selected[:, 0],  # prev_selected for next step's obs
            selected[:, 1],
            self._holding_special[:, 0],
            self._holding_special[:, 1],
        )

        # ── Extract state for rewards ─────────────────────────
        p1_dead = np.array(raw.p1_is_dead, dtype=bool)
        p2_dead = np.array(raw.p2_is_dead, dtype=bool)
        p1_gh = np.array(raw.p1_guard_health, dtype=np.int64)
        p2_gh = np.array(raw.p2_guard_health, dtype=np.int64)

        terminated = p1_dead | p2_dead
        truncated = self._t >= self.max_t

        # ── Rewards ───────────────────────────────────────────
        p1_rewards = np.zeros(N, dtype=np.float64)
        p2_rewards = np.zeros(N, dtype=np.float64)

        # Guard break rewards
        if self.guard_break_reward_value != 0:
            p2_gb = p2_gh < self._last_guard_health[:, 1]
            p1_gb = p1_gh < self._last_guard_health[:, 0]

            if self.use_reward_budget:
                self._reward_budget[p2_gb, 0] -= self.guard_break_reward_value
                self._reward_budget[p1_gb, 1] -= self.guard_break_reward_value

            p1_rewards[p2_gb] += self.guard_break_reward_value
            p2_rewards[p2_gb] -= self.guard_break_reward_value
            p2_rewards[p1_gb] += self.guard_break_reward_value
            p1_rewards[p1_gb] -= self.guard_break_reward_value

        # Win/loss rewards (zero-sum via reward budget)
        p2_dead_f = p2_dead.astype(np.float64)
        p1_dead_f = p1_dead.astype(np.float64)
        p1_rewards += self._reward_budget[:, 0] * p2_dead_f
        p2_rewards -= self._reward_budget[:, 0] * p2_dead_f
        p2_rewards += self._reward_budget[:, 1] * p1_dead_f
        p1_rewards -= self._reward_budget[:, 1] * p1_dead_f

        # ── Update state ──────────────────────────────────────
        self._prev_executed = to_execute
        self._prev_selected = selected
        self._last_guard_health[:, 0] = p1_gh
        self._last_guard_health[:, 1] = p2_gh

        # ── Auto-reset done envs ──────────────────────────────
        done = terminated | truncated
        if done.any():
            self.vec_game.batch_reset(done)
            self._reset_vec_env_state(done)

            # Re-encode post-reset obs for done envs so the
            # caller gets reset observations in the same step
            # as the terminal rewards/dones.
            reset_raw = self.vec_game.batch_reset(done)
            reset_obs = self._encoder.encode(
                reset_raw,
                self._prev_selected[:, 0],
                self._prev_selected[:, 1],
                self._holding_special[:, 0],
                self._holding_special[:, 1],
            )
            obs["p1"][done] = reset_obs["p1"][done]
            obs["p2"][done] = reset_obs["p2"][done]

            # Guard-break detection restarts from the reset guard health.
            self._last_guard_health[done, 0] = np.asarray(
                reset_raw.p1_guard_health, dtype=np.int64
            )[done]
            self._last_guard_health[done, 1] = np.asarray(
                reset_raw.p2_guard_health, dtype=np.int64
            )[done]

        rewards = {"p1": p1_rewards, "p2": p2_rewards}
        terminateds = {"p1": terminated, "p2": terminated}
        truncateds = {"p1": truncated, "p2": truncated}
        infos = {"p1": {}, "p2": {}}

        return obs, rewards, terminateds, truncateds, infos

    def _reset_vec_env_state(self, mask: np.ndarray):
        """Reset Python-side state for environments indicated by mask."""
        self._t[mask] = 0
        self._action_queue[mask] = constants.EnvActions.NONE
        self._prev_selected[mask] = constants.EnvActions.NONE
        self._prev_executed[mask] = constants.EnvActions.NONE
        self._holding_special[mask] = False
        self._reward_budget[mask] = self.win_reward_scaling_coeff

    # ──────────────────────────────────────────────────────────
    # C backend
    # ──────────────────────────────────────────────────────────

    def _init_c(self, config):
        from footsiesgym.c.runtime import CRuntime

        # CudaEnv has no raw_fields().
        if self.return_fight_state_in_infos and (
            self.num_envs != 1 or self.device != "cpu"
        ):
            raise ValueError(
                "return_fight_state_in_infos with backend='c' needs num_envs=1 "
                "and device='cpu'."
            )
        self._c_env = CRuntime(
            self.num_envs,
            config,
            device=self.device,
            tensor_type=self.tensor_type,
            num_threads=config.get("num_threads", 1 if self.num_envs == 1 else None),
            impl=config.get("impl", "auto"),
        )

    def _reset_c(self, seed):
        # The game is deterministic: there is nothing to seed.
        self.agents = self.possible_agents.copy()
        obs = self._c_env.reset()
        if self.vectorized:
            return obs, {a: {} for a in self.agents}
        observations = {a: obs[a][0] for a in self.agents}
        return observations, self._c_infos()

    def _c_infos(self):
        """With ``return_fight_state_in_infos``: the raw state of the game
        (the ``RAW_STATE`` fields), the same for each agent."""
        if not self.return_fight_state_in_infos:
            return {a: {} for a in self.possible_agents}
        raw = self._c_env._env.raw_fields()
        state = {name: value[0].item() for name, value in raw.items()}
        return {a: dict(state) for a in self.possible_agents}

    def _step_c(self, actions):
        if self.vectorized:
            # Finished games reset inside step, as on the game server.
            obs, rew, term, trunc = self._c_env.step(actions)
            return obs, rew, term, trunc, {a: {} for a in self.agents}
        actions = {a: np.array([int(actions[a])], np.int32) for a in self.agents}
        # No automatic reset: PettingZoo returns the terminal observation.
        obs, rew, term, trunc = self._c_env.step(actions, autoreset=False)
        agents = self.possible_agents
        observations = {a: obs[a][0] for a in agents}
        rewards = {a: float(rew[a][0]) for a in agents}
        terminateds = {a: bool(term[a][0]) for a in agents}
        truncateds = {a: bool(trunc[a][0]) for a in agents}
        infos = self._c_infos()
        if terminateds["p1"] or truncateds["p1"]:
            self.agents = []
        return observations, rewards, terminateds, truncateds, infos

    # ──────────────────────────────────────────────────────────
    # Shared utilities
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _convert_to_charge_action(action: int) -> int:
        if action == constants.EnvActions.BACK:
            return constants.EnvActions.BACK_ATTACK
        elif action == constants.EnvActions.FORWARD:
            return constants.EnvActions.FORWARD_ATTACK
        elif action == constants.EnvActions.BACK_ATTACK:
            return constants.EnvActions.BACK_ATTACK
        elif action == constants.EnvActions.FORWARD_ATTACK:
            return constants.EnvActions.FORWARD_ATTACK
        else:
            return constants.EnvActions.ATTACK

    @staticmethod
    def _convert_special_charge_to_base_action(action: int) -> int:
        if action == constants.EnvActions.SPECIAL_CHARGE:
            return constants.EnvActions.NONE
        elif action == constants.EnvActions.FORWARD_SPECIAL_CHARGE:
            return constants.EnvActions.FORWARD
        elif action == constants.EnvActions.BACK_SPECIAL_CHARGE:
            return constants.EnvActions.BACK
        raise ValueError(
            f"Invalid special charge action: {action}, expected "
            "one of SPECIAL_CHARGE, FORWARD_SPECIAL_CHARGE, "
            "BACK_SPECIAL_CHARGE."
        )

    def _launch_binaries(self, port: int):
        system = platform.system().lower()
        if system == "linux":
            binary_platform = "linux"
        elif system == "darwin":
            binary_platform = "mac"
        else:
            raise RuntimeError(
                "Binary launching is only supported on Linux and "
                "macOS. Please launch the footsies server manually."
            )

        binary_manager = get_binary_manager()
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        binary_subdir = (
            "footsies_binaries_headless"
            if self.headless
            else "footsies_binaries_windowed"
        )
        binary_path = os.path.join(
            project_root,
            "binaries",
            binary_subdir,
            binary_manager.executable_relpath(binary_platform, self.headless),
        )

        if not os.path.exists(binary_path):
            binaries_dir = os.path.join(project_root, "binaries")
            if not binary_manager.ensure_binaries_extracted(
                binary_platform,
                target_dir=binaries_dir,
                headless=self.headless,
            ):
                raise FileNotFoundError(
                    "Failed to download and extract footsies "
                    "binaries. Please check your internet "
                    "connection and try again."
                )
            if not os.path.exists(binary_path):
                raise FileNotFoundError(
                    f"Failed to find footsies binary at "
                    f"{binary_path} after extraction."
                )

        if not os.access(binary_path, os.X_OK):
            os.chmod(binary_path, 0o755)

        if binary_platform == "mac":
            # Ad-hoc re-sign so Gatekeeper allows the downloaded binary,
            # then run under Rosetta (Grpc.Core is x86_64-only).
            sign_target = (
                os.path.join(project_root, "binaries", binary_subdir)
                if not self.headless
                else binary_path
            )
            subprocess.run(
                ["codesign", "--force", "--deep", "--sign", "-", sign_target],
                check=False,
                capture_output=True,
            )
            command = ["arch", "-x86_64", binary_path]
        else:
            command = [binary_path]

        # -batchmode disables rendering, so the windowed build would only
        # show a black window.
        if self.headless:
            command.append("-batchmode")
        command += ["--grpc", "--port", str(port)]

        if (
            binary_platform == "linux"
            and not self.headless
            and not os.environ.get("DISPLAY")
        ):
            print(
                "Warning: DISPLAY environment variable not set. "
                "Windowed mode may not work in WSL."
            )

        print("Launching with command:", command)

        # Output is discarded: an unread PIPE fills up and blocks the game.
        self.server_process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        binary_type = "headless" if self.headless else "windowed"
        self._wait_for_server(port)
        print(f"Launched {binary_type} footsies binary on port " f"{port}.")

    def _wait_for_server(self, port: int, timeout: float = 60.0):
        """Blocks until the game server accepts connections on ``port``."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.server_process.poll() is not None:
                raise RuntimeError(
                    "Footsies server exited with code "
                    f"{self.server_process.returncode} before it started."
                )
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                    return
            except OSError:
                time.sleep(0.25)
        raise TimeoutError(
            f"Footsies server did not open port {port} within {timeout:.0f}s."
        )

    def close(self):
        """Clean up resources when the environment is closed."""
        if hasattr(self, "server_process") and self.server_process is not None:
            try:
                self.server_process.terminate()
                self.server_process.wait(timeout=5)
                print(
                    "Terminated footsies server process "
                    f"(PID: {self.server_process.pid})."
                )
            except subprocess.TimeoutExpired:
                self.server_process.kill()
                self.server_process.wait()
                print(
                    "Force killed footsies server process "
                    f"(PID: {self.server_process.pid})."
                )
            except Exception as e:
                print(f"Error terminating server process: {e}")
            finally:
                self.server_process = None

    def __del__(self):
        self.close()
