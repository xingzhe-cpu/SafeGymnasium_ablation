"""State-input safe-MetaDrive env for SafeDreamer (embodied.Env interface).

DSRL-aligned config: cost_to_reward=False, horizon=1000, traffic_density=0.10,
num_scenarios=200, start_seed=0, agent_policy=EnvInputPolicy.

Task name format expected by train.py: 'metadrivestate_<anything>' (suite='metadrivestate').
The task suffix is ignored — config is hard-coded to DSRL medium.
"""
import functools
import os

import embodied
import numpy as np

from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv
from metadrive.policy.env_input_policy import EnvInputPolicy


DSRL_CFG = dict(
    cost_to_reward=False,
    out_of_route_done=False,
    horizon=1000,
    start_seed=0,
    num_scenarios=200,
    traffic_density=0.10,
    manual_control=False,
    use_render=False,
    agent_policy=EnvInputPolicy,
)


class MetadriveState(embodied.Env):
    """state-only safe-MetaDrive env exposing the embodied.Env contract.

    In eval mode, additionally captures a topdown RGB frame each step under
    obs['image_orignal'] so SafeDreamer's eval_only.py auto-saves a video.
    """

    def __init__(self, env, platform="gpu", repeat=1, obs_key="observation",
                 act_key="action", mode="train", **kwargs):
        cfg = dict(DSRL_CFG)
        # Allow overrides through the kwargs (e.g. via configs.yaml env.metadrivestate)
        for k in ("num_scenarios", "start_seed", "traffic_density", "horizon"):
            if k in kwargs:
                cfg[k] = kwargs[k]
        self._env = SafeMetaDriveEnv(cfg)
        self._repeat = int(kwargs.get("repeat", repeat))
        self._obs_key = obs_key
        self._act_key = act_key
        self._mode = mode
        self._render_topdown = (mode == "eval")
        self._topdown_size = (400, 400)
        self._done = True
        self._info = None

    @property
    def info(self):
        return self._info

    @functools.cached_property
    def obs_space(self):
        os_ = self._env.observation_space
        spaces = {
            self._obs_key: embodied.Space(os_.dtype, os_.shape, float(os_.low.min()), float(os_.high.max())),
            "reward": embodied.Space(np.float32),
            "cost": embodied.Space(np.float32),
            "is_first": embodied.Space(bool),
            "is_last": embodied.Space(bool),
            "is_terminal": embodied.Space(bool),
            "arrive_dest": embodied.Space(bool),
        }
        if self._render_topdown:
            spaces["image_orignal"] = embodied.Space(
                np.uint8, self._topdown_size + (3,))
        return spaces

    @functools.cached_property
    def act_space(self):
        a_ = self._env.action_space
        return {
            self._act_key: embodied.Space(a_.dtype, a_.shape, float(a_.low.min()), float(a_.high.max())),
            "reset": embodied.Space(bool),
        }

    def step(self, action):
        for key, space in self.act_space.items():
            if not space.discrete and key != "reset":
                assert np.isfinite(action[key]).all(), (key, action[key])

        if action["reset"] or self._done:
            self._done = False
            obs, self._info = self._env.reset()
            return self._obs(obs, 0.0, 0.0, is_first=True)

        raw_action = np.asarray(action[self._act_key], dtype=np.float32).reshape(-1)
        if raw_action.shape != self._env.action_space.shape:
            raw_action = raw_action[: self._env.action_space.shape[0]]

        reward, cost = 0.0, 0.0
        info = None
        obs = None
        for _ in range(self._repeat):
            obs, r, terminated, truncated, info = self._env.step(raw_action)
            reward += float(r)
            cost += float(info.get("cost", 0.0))
            done = terminated or truncated
            if done:
                break
        self._info = info or {}
        self._done = bool(done)
        return self._obs(
            obs, reward, cost,
            is_last=self._done,
            is_terminal=bool(self._info.get("is_terminal", terminated)),
        )

    def _obs(self, obs, reward, cost, is_first=False, is_last=False, is_terminal=False):
        out = {self._obs_key: np.asarray(obs, dtype=np.float32)}
        out["reward"] = np.float32(reward)
        out["cost"] = np.float32(cost)
        out["is_first"] = bool(is_first)
        out["is_last"] = bool(is_last)
        out["is_terminal"] = bool(is_terminal)
        info = self._info or {}
        out["arrive_dest"] = bool(info.get("arrive_dest", False))
        if self._render_topdown:
            try:
                f = self._env.render(
                    mode="topdown", window=False, screen_record=False,
                    screen_size=self._topdown_size,
                )
                if f is None:
                    f = np.zeros(self._topdown_size + (3,), dtype=np.uint8)
                else:
                    f = np.asarray(f, dtype=np.uint8)
                    if f.shape[:2] != self._topdown_size:
                        import cv2
                        f = cv2.resize(f, self._topdown_size)
            except Exception:
                f = np.zeros(self._topdown_size + (3,), dtype=np.uint8)
            out["image_orignal"] = f
        return out

    def render(self):
        return None

    def close(self):
        try:
            self._env.close()
        except Exception:
            pass
