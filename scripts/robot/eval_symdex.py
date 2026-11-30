import os

# Isaac Lab shares the GPU -> stop JAX from grabbing 75% of its memory.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import functools
import json
import pprint

import gymnasium as gym
import jax
import numpy as np
import tensorflow as tf
from absl import app, flags

from openx.envs.symdex_client import SymdexClientEnv
from openx.envs.wrappers import wrap_env
from openx.utils.evaluate import eval_policy, load_checkpoint

FLAGS = flags.FLAGS
flags.DEFINE_string("path", None, "Run dir (latest step) or <run_dir>/<step>.", required=True)
flags.DEFINE_string("server_url", "http://127.0.0.1:5555", "URL of policy_eval_server.py.")
flags.DEFINE_integer("num_ep", 50, "Number of evaluation episodes.")
flags.DEFINE_integer("seed", 0, "Episode i resets the sim with seed+i (same initial states across policies).")
flags.DEFINE_string("out", None, "Optional json file for the metrics.")


def main(_):
    tf.config.set_visible_devices([], "GPU")

    alg, state, dataset_statistics, config = load_checkpoint(FLAGS.path)
    task = next(iter(config.dataloader.datasets.keys()))
    structure = config.structure.to_dict()
    dataloader = config.dataloader.to_dict()

    def make_env():
        env = SymdexClientEnv(task, FLAGS.server_url, base_seed=FLAGS.seed)
        return wrap_env(
            env, 
            structure=structure,
            dataset_statistics=dataset_statistics[task],
            n_obs=dataloader["n_obs"],
            n_action=dataloader["n_action"],
            exec_horizon=config.exec_horizon,
            augment_kwargs=dataloader.get("augment_kwargs", dict()),
        )

    env = gym.vector.SyncVectorEnv([make_env])
    predict = functools.partial(jax.jit(alg.predict), state)
    metrics = eval_policy(env, predict, jax.random.PRNGKey(FLAGS.seed), num_ep=FLAGS.num_ep)

    summary = {k: float(np.mean(v)) for k, v in metrics.items()}
    summary.update(num_ep=int(len(metrics["success"])), path=os.path.abspath(FLAGS.path), seed=FLAGS.seed)
    print("#########", task, "#########")
    pprint.pprint(summary)
    if FLAGS.out:
        with open(FLAGS.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    app.run(main)
