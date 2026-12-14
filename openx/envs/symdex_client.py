import io
from typing import Dict

import gymnasium as gym
import numpy as np
import requests
import tensorflow as tf

from openx.data.datasets.symdex import symdex_dataset_transform, _load_tasks
from openx.data.utils import StateEncoding


def _pack(d: Dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in d.items()})
    return buf.getvalue()


def _unpack(b: bytes) -> Dict:
    with np.load(io.BytesIO(b), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _span(b):
    return b[1] - b[0]


class SymdexClientEnv(gym.Env):
    def __init__(self, task: str, server_url: str = "http://127.0.0.1:5555", base_seed: int = 0,
                 timeout: float = 300.0, shutdown_server: bool = False):
        super().__init__()
        cfg = _load_tasks(task)
        self.task = task
        self.url = server_url.rstrip("/")
        self.timeout = timeout
        self.next_seed = base_seed
        self.shutdown_server = shutdown_server
        self.session = requests.Session()

        self.action = cfg["action_slices"]
        self.action_dim = cfg["action_dim"]
        self.n_arm = _span(self.action["left_arm"])
        self.n_hand = _span(self.action["left_hand"])
        misc = cfg["state_slices"]["misc"]
        misc = [misc] if isinstance(misc[0], int) else misc
        misc_dim = sum(_span(m) for m in misc)

        self.observation_space = gym.spaces.Dict(
            dict(
                image=gym.spaces.Dict(dict(agent=gym.spaces.Box(shape=(128, 128, 3), low=0, high=255, dtype=np.uint8))),
                state=gym.spaces.Dict(
                    {
                        StateEncoding.EE_POS: gym.spaces.Box(shape=(6,), low=-np.inf, high=np.inf, dtype=np.float32),
                        StateEncoding.EE_ROT6D: gym.spaces.Box(shape=(12,), low=-np.inf, high=np.inf, dtype=np.float32),
                        StateEncoding.HAND_POS: gym.spaces.Box(shape=(2*self.n_hand,), low=-np.inf, high=np.inf, dtype=np.float32),
                        StateEncoding.MISC: gym.spaces.Box(shape=(misc_dim,), low=-np.inf, high=np.inf, dtype=np.float32),
                    }
                ),
            )
        )
        self.action_space = gym.spaces.Dict(
            dict(
                desired_delta=gym.spaces.Dict(
                    {
                        StateEncoding.JOINT_POS: gym.spaces.Box(shape=(2*self.n_arm,), low=-1.0, high=1.0, dtype=np.float32),
                        StateEncoding.HAND_POS: gym.spaces.Box(shape=(2*self.n_hand,), low=-1.0, high=1.0, dtype=np.float32),
                    }
                )
            )
        )

    def _post(self, route: str, payload: Dict) -> Dict:
        r = self.session.post(f"{self.url}/{route}", data=_pack(payload), timeout=self.timeout)
        r.raise_for_status()
        return _unpack(r.content)

    def _format_obs(self, resp: Dict) -> Dict:
        """Raw Isaac obs -> training format"""
        ep = {
            "observation": {
                "state": tf.constant(resp["policy"][None].astype(np.float32)),
                "image": tf.constant(resp["vision"][None].astype(np.uint8)),
            },
            "action": tf.zeros((1, self.action_dim), dtype=tf.float32),
            "episode_metadata": {
                "ep_idx": tf.constant(0, tf.int32),
                "operator": tf.constant(0, tf.int32),
                "quality_score": tf.constant(0.0, tf.float32),
            },
        }
        ep = symdex_dataset_transform(ep, self.task, shift_action=False)
        return tf.nest.map_structure(lambda x: np.asarray(x)[0], ep["observation"])

    def _to_raw_action(self, action: Dict) -> np.ndarray:
        """Inverse of symdex_dataset_transform's action concat: [left, right] -> raw [right, left]."""
        joint = np.asarray(action["desired_delta"][StateEncoding.JOINT_POS], dtype=np.float32)
        hand = np.asarray(action["desired_delta"][StateEncoding.HAND_POS], dtype=np.float32)
        raw_action = np.zeros(self.action_dim, dtype=np.float32)
        raw_action[slice(*self.action["left_arm"])] = joint[:self.n_arm]
        raw_action[slice(*self.action["right_arm"])] = joint[self.n_arm:]
        raw_action[slice(*self.action["left_hand"])] = hand[:self.n_hand]
        raw_action[slice(*self.action["right_hand"])] = hand[self.n_hand:]
        return np.clip(raw_action, -1.0, 1.0)

    # -------------------------- gym api --------------------------------------
    def reset(self, *, seed=None, options=None):
        ep_seed = self.next_seed if seed is None else seed
        self.next_seed += 1
        resp = self._post("reset", {"seed": ep_seed})
        return self._format_obs(resp), {}

    def step(self, action: Dict):
        resp = self._post("step", {"action": self._to_raw_action(action)})
        return (
            self._format_obs(resp),
            float(resp["reward"]),
            bool(resp["terminated"]),
            bool(resp["truncated"]),
            {"success": bool(resp["success"])},
        )

    def close(self):
        if self.shutdown_server:
            try:
                self._post("shutdown", {"shutdown": 1})
            except requests.exceptions.RequestException:
                pass  # server already gone
            self.shutdown_server = False  # only once
        self.session.close()
