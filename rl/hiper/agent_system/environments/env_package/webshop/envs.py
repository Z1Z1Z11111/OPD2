# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import ray
import gym
import numpy as np

DEFAULT_CANONICAL_SPLIT_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../../../data/webshop/canonical_split_1k_seed0.json")
)


def apply_canonical_webshop_split(env, split_path: str = DEFAULT_CANONICAL_SPLIT_PATH) -> dict:
    """Force deterministic shared `product_prices` and `goals` across all WebShop workers/evaluators."""
    with open(split_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    env.server.product_prices = {str(k): float(v) for k, v in payload["product_prices"].items()}
    env.server.goals = list(payload["goals"])
    env.server.weights = [float(g["weight"]) for g in env.server.goals]
    env.server.cum_weights = [0.0] + np.cumsum(env.server.weights).tolist()
    return payload

# -----------------------------------------------------------------------------
# Ray remote worker actor -----------------------------------------------------
# -----------------------------------------------------------------------------

class WebshopWorker:
    """Ray remote actor that replaces the worker function.
    Each actor hosts a *WebAgentTextEnv* instance.
    """
    
    def __init__(self, seed, env_kwargs):
        # Lazy import avoids CUDA initialisation issues
        import sys
        import os
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'webshop'))
        sys.path.append(project_root)
        from web_agent_site.envs import WebAgentTextEnv  # noqa: WPS433 (runtime import)

        raw_kwargs = dict(env_kwargs or {})
        self.canonical_split_path = raw_kwargs.pop("canonical_split_path", DEFAULT_CANONICAL_SPLIT_PATH)
        self.use_canonical_split = bool(raw_kwargs.pop("use_canonical_split", True))
        raw_kwargs.pop("split_name", None)
        raw_kwargs.pop("envs_per_worker", None)
        raw_kwargs['seed'] = seed
        self.env = WebAgentTextEnv(**raw_kwargs)
        self._split_meta = None
        if self.use_canonical_split:
            if not self.canonical_split_path or not os.path.isfile(self.canonical_split_path):
                raise FileNotFoundError(
                    f"Canonical WebShop split required (use_canonical_split=True) but not found: {self.canonical_split_path!r}"
                )
            payload = apply_canonical_webshop_split(self.env, self.canonical_split_path)
            self._split_meta = {
                "train_indices": payload["train_indices"],
                "dev_indices": payload["dev_indices"],
                "test_indices": payload["test_indices"],
            }
    
    def step(self, action):
        """Execute a step in the environment"""
        obs, reward, done, info = self.env.step(action)
        info = dict(info or {})  # make a *copy* so we can mutate safely
        info['available_actions'] = self.env.get_available_actions()
        info['task_score'] = reward

        # Redefine reward. We only use rule-based reward - win for 10, lose for 0.
        if done and reward == 1.0:
            info['won'] = True
            reward = 10.0
        else:
            info['won'] = False
            reward = 0

        return obs, reward, done, info
    
    def reset(self, idx):
        """Reset the environment with given session index"""
        obs, info = self.env.reset(session=idx)
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['won'] = False
        return obs, info
    
    def render(self, mode_for_render):
        """Render the environment"""
        rendered = self.env.render(mode=mode_for_render)
        return rendered
    
    def get_available_actions(self):
        """Get available actions"""
        return self.env.get_available_actions()
    
    def get_goals(self):
        """Get environment goals"""
        return self.env.server.goals

    def get_split_meta(self):
        """Return canonical zero-leak split index lists if enabled."""
        return self._split_meta
    
    def close(self):
        """Close the environment"""
        self.env.close()


class WebshopWorkerGroup:
    """Ray remote actor hosting multiple *WebAgentTextEnv* instances sharing one SimServer/JVM."""

    def __init__(self, worker_id: int, seeds: list[int], env_kwargs: dict):
        import sys
        import os

        if not seeds:
            raise ValueError("WebshopWorkerGroup requires at least one seed")

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'webshop'))
        sys.path.append(project_root)
        from web_agent_site.envs import WebAgentTextEnv  # noqa: WPS433 (runtime import)

        raw_kwargs = dict(env_kwargs or {})
        self.canonical_split_path = raw_kwargs.pop("canonical_split_path", DEFAULT_CANONICAL_SPLIT_PATH)
        self.use_canonical_split = bool(raw_kwargs.pop("use_canonical_split", True))
        raw_kwargs.pop("split_name", None)
        raw_kwargs.pop("envs_per_worker", None)
        raw_kwargs.pop("server", None)
        raw_kwargs.pop("session_prefix", None)

        wid = int(worker_id)
        base_kwargs = dict(raw_kwargs)
        base_kwargs["seed"] = int(seeds[0])
        base_kwargs["session_prefix"] = f"w{wid}_e0_"
        base_env = WebAgentTextEnv(**base_kwargs)

        self._split_meta = None
        if self.use_canonical_split:
            if not self.canonical_split_path or not os.path.isfile(self.canonical_split_path):
                raise FileNotFoundError(
                    f"Canonical WebShop split required (use_canonical_split=True) but not found: {self.canonical_split_path!r}"
                )
            payload = apply_canonical_webshop_split(base_env, self.canonical_split_path)
            self._split_meta = {
                "train_indices": payload["train_indices"],
                "dev_indices": payload["dev_indices"],
                "test_indices": payload["test_indices"],
            }

        self.envs = [base_env]
        for local_idx, slot_seed in enumerate(seeds[1:], start=1):
            slot_kwargs = dict(raw_kwargs)
            slot_kwargs["seed"] = int(slot_seed)
            slot_kwargs["server"] = base_env.server
            slot_kwargs["session_prefix"] = f"w{wid}_e{local_idx}_"
            self.envs.append(WebAgentTextEnv(**slot_kwargs))

        assert all(e.server is base_env.server for e in self.envs), "Grouped envs must share SimServer"
        assert len({id(e.browser) for e in self.envs}) == len(self.envs), "Grouped envs must have distinct browsers"

    def step_batch(self, actions: list[str]):
        if len(actions) != len(self.envs):
            raise ValueError(f"Expected {len(self.envs)} actions, got {len(actions)}")
        results = []
        for env, action in zip(self.envs, actions):
            obs, reward, done, info = env.step(action)
            info = dict(info or {})
            info["available_actions"] = env.get_available_actions()
            info["task_score"] = reward

            if done and reward == 1.0:
                info["won"] = True
                reward = 10.0
            else:
                info["won"] = False
                reward = 0
            results.append((obs, reward, done, info))
        return results

    def reset_batch(self, idxs: list[int]):
        if len(idxs) != len(self.envs):
            raise ValueError(f"Expected {len(self.envs)} reset indices, got {len(idxs)}")
        results = []
        for env, raw_idx in zip(self.envs, idxs):
            idx = int(raw_idx)
            prev_sid = getattr(env, "session", None)
            if prev_sid is not None:
                env.server.user_sessions.pop(prev_sid, None)
            new_sid = f"{env.session_prefix}{idx}" if env.session_prefix is not None else str(idx)
            env.server.user_sessions.pop(new_sid, None)

            obs, info = env.reset(session=idx)
            info = dict(info or {})
            info["available_actions"] = env.get_available_actions()
            info["won"] = False
            results.append((obs, info))
        return results

    def render_one(self, local_idx: int, mode_for_render: str):
        return self.envs[local_idx].render(mode=mode_for_render)

    def render_batch(self, mode_for_render: str):
        return [e.render(mode=mode_for_render) for e in self.envs]

    def get_goals(self):
        return self.envs[0].server.goals

    def get_split_meta(self):
        return self._split_meta

    def close(self):
        for env in self.envs:
            env.close()
        self.envs[0].server.user_sessions.clear()


# -----------------------------------------------------------------------------
# Vectorised Ray environment --------------------------------------------------
# -----------------------------------------------------------------------------

class WebshopMultiProcessEnv(gym.Env):
    """A vectorised, Ray-based wrapper around *WebAgentTextEnv*.

    ``info`` dictionaries returned by :py:meth:`step` **and** :py:meth:`reset`
    automatically contain the key ``'available_actions'`` so downstream RL code
    can obtain the *legal* action set without extra IPC overhead.
    """
    def __init__(
        self,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: dict = None,
        is_train: bool = True,
        env_kwargs: dict = None,
    ) -> None:
        super().__init__()
        self._workers = []  # initialize early so __del__ is safe on partial init

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()

        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.is_train = is_train
        if not is_train: assert group_n == 1

        self._rng = np.random.RandomState(seed)

        self._env_kwargs = env_kwargs if env_kwargs is not None else {'observation_mode': 'text', 'num_products': None}

        if resources_per_worker is None:
            resources_per_worker = {}

        # -------------------------- Ray actors setup --------------------------
        default_epw = int(os.environ.get("WEBSHOP_ENVS_PER_WORKER", "16") or "16")
        envs_per_worker = max(1, int((self._env_kwargs or {}).get("envs_per_worker", default_epw)))
        self.envs_per_worker = min(envs_per_worker, self.num_processes)

        if resources_per_worker:
            env_worker = ray.remote(**resources_per_worker)(WebshopWorkerGroup)
        else:
            env_worker = ray.remote(WebshopWorkerGroup)
        self._workers = []
        self._worker_slices = []
        worker_id = 0
        for start in range(0, self.num_processes, self.envs_per_worker):
            end = min(start + self.envs_per_worker, self.num_processes)
            slot_seeds = [seed + (i // self.group_n) for i in range(start, end)]
            self._worker_slices.append((start, end))
            self._workers.append(env_worker.remote(worker_id, slot_seeds, self._env_kwargs))
            worker_id += 1
        print(
            f"[WebshopMultiProcessEnv] spawned {len(self._workers)} Ray actor(s) "
            f"for {self.num_processes} env(s) (envs_per_worker={self.envs_per_worker})"
        )

        split_meta = ray.get(self._workers[0].get_split_meta.remote())
        split_name = str((self._env_kwargs or {}).get("split_name", "") or "").strip().lower()
        if split_meta is not None:
            if self.is_train or split_name == "train":
                self.goal_idxs = list(split_meta["train_indices"])
            elif split_name == "test":
                self.goal_idxs = list(split_meta["test_indices"])
            else:
                # Default validation during RL uses held-out `dev` (200 tasks), keeping `test` (500) untouched.
                self.goal_idxs = list(split_meta["dev_indices"])
            print(f"[WebshopMultiProcessEnv] canonical split active: is_train={self.is_train}, split={split_name or ('train' if self.is_train else 'dev')}, n_goals={len(self.goal_idxs)}")
        else:
            goals_future = self._workers[0].get_goals.remote()
            goals = ray.get(goals_future)
            if not self.is_train:
                self.goal_idxs = range(500)
            else:
                self.goal_idxs = range(500, len(goals))
            print(self.goal_idxs)

    # ------------------------------------------------------------------
    # Base API ----------------------------------------------------------
    # ------------------------------------------------------------------

    def step(self, actions: list[str]):
        if len(actions) != self.num_processes:
            raise ValueError(
                f'Expected {self.num_processes} actions, got {len(actions)}',
            )

        # Send step commands to all worker groups
        futures = [
            worker.step_batch.remote(actions[start:end])
            for worker, (start, end) in zip(self._workers, self._worker_slices)
        ]

        # Collect results in exact slot order
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for chunk in ray.get(futures):
            for obs, reward, done, info in chunk:
                obs_list.append(obs)
                reward_list.append(reward)
                done_list.append(done)
                info_list.append(info)

        return obs_list, reward_list, done_list, info_list

    def reset(self):
        idx = self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)
        idx = np.repeat(idx, self.group_n).tolist()

        # Send reset commands to all worker groups
        futures = [
            worker.reset_batch.remote(idx[start:end])
            for worker, (start, end) in zip(self._workers, self._worker_slices)
        ]

        # Collect results in exact slot order
        obs_list, info_list = [], []
        for chunk in ray.get(futures):
            for obs, info in chunk:
                obs_list.append(obs)
                info_list.append(info)

        return obs_list, info_list

    # ------------------------------------------------------------------
    # Convenience helpers ----------------------------------------------
    # ------------------------------------------------------------------

    def render(self, mode: str = 'text', env_idx: int = None):
        if env_idx is not None:
            for worker, (start, end) in zip(self._workers, self._worker_slices):
                if start <= env_idx < end:
                    return ray.get(worker.render_one.remote(env_idx - start, mode))
            raise IndexError(f"env_idx {env_idx} out of range for {self.num_processes} envs")

        futures = [worker.render_batch.remote(mode) for worker in self._workers]
        return [item for chunk in ray.get(futures) for item in chunk]

    # ------------------------------------------------------------------
    # Clean‑up ----------------------------------------------------------
    # ------------------------------------------------------------------

    def close(self):
        if getattr(self, '_closed', False):
            return

        workers = getattr(self, '_workers', None) or []
        try:
            if workers and ray.is_initialized():
                close_futures = [worker.close.remote() for worker in workers]
                ray.get(close_futures)
        except Exception:
            pass

        for worker in workers:
            try:
                ray.kill(worker)
            except Exception:
                pass

        self._closed = True

    def __del__(self):  # noqa: D401
        self.close()


# -----------------------------------------------------------------------------
# Factory helper --------------------------------------------------------------
# -----------------------------------------------------------------------------

def build_webshop_envs(
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: dict = None,
    is_train: bool = True,
    env_kwargs: dict = None,
):
    """Mirror *build_sokoban_envs* so higher‑level code can swap seamlessly."""
    return WebshopMultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs,
    )