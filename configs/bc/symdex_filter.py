# Diffusion Policy on symdex with S_DemInf / S_DemInf->S_coord top-K filtering.
#   config_str = "task,method,K,seed"
#   method: "deminf"        -> top-K by S_DemInf
#           "deminf_coord"  -> top-1.5K by S_DemInf, then top-K by S_coord
#           "random"        -> K episodes uniformly at random (seeded by `seed`)
import os

import optax
import tensorflow as tf
from ml_collections import ConfigDict

from openx.algs.bc import BehaviorCloning
from openx.data.datasets.symdex import symdex_dataset_transform
from openx.data.filters import filter_by_topk, filter_random_k
from openx.data.utils import NormalizationType, StateEncoding
from openx.networks.action_heads.ddpm import DDPMActionHead
from openx.networks.components.mlp import MLP
from openx.networks.components.resnet import ResNet18
from openx.networks.components.unet import ConditionalUnet1D
from openx.networks.core import Concatenate, MultiEncoder
from openx.utils.spec import ModuleSpec

SCORE_ROOT = "/home/qianhui/deminf/symdex_scores"
NUM_EPISODES = {"threading": 241, "pouring": 241, "pickObject": 240, "insertDrawer": 240}
DEMINF_SCORE = "ksg"
COORD_SCORE = "scoord_raw"


def get_config(config_str="pickObject,deminf,100,1"):
    task, method, k, seed = config_str.split(",")
    assert method in ["deminf", "deminf_coord", "random"]
    k, seed = int(k), int(seed)

    score_seed = "seed_" + str(((seed - 1) % 3) + 1)  # map seeds 1,2,3 -> seed_1, seed_2, seed_3
    deminf_path = os.path.join(SCORE_ROOT, task, score_seed, DEMINF_SCORE, task + ".pkl")
    coord_path = os.path.join(SCORE_ROOT, task, score_seed, COORD_SCORE, task + ".pkl") if method == "deminf_coord" else None
    if method == "random":
        train_filter = ModuleSpec.create(filter_random_k, NUM_EPISODES[task], k, seed)
    elif method == "deminf":
        train_filter = ModuleSpec.create(filter_by_topk, deminf_path, k)
    elif method == "deminf_coord":
        train_filter = ModuleSpec.create(filter_by_topk, deminf_path, k, coord_path=coord_path, num_stages=1.5)

    structure = {  # description of data, which fields to keep and how to normalize each one.
        "observation": {
            "state": {
                StateEncoding.EE_POS: NormalizationType.GAUSSIAN,
                StateEncoding.EE_ROT6D: NormalizationType.GAUSSIAN,
                StateEncoding.HAND_POS: NormalizationType.GAUSSIAN,
                StateEncoding.MISC: NormalizationType.GAUSSIAN,
            },
            "image": {"agent": (128, 128)},
        },
        "action": {
            "desired_delta": {
                StateEncoding.JOINT_POS: NormalizationType.BOUNDS,  # 12 = [left 6, right 6]
                StateEncoding.HAND_POS: NormalizationType.BOUNDS,   # 32 = [left 16, right 16]
            },
        },
    }

    dataloader = dict(  # build tf.data pipeline turning raw episodes into normalized, chunked, shuffled, augmented batches
        datasets={
            task: dict(
                path=f"/home/qianhui/deminf/symdex_rlds/sym_dex/{task}/1.0.0",
                train_split="train+val",
                transform=ModuleSpec.create(symdex_dataset_transform, task=task, shift_action=True),
                train_filter=train_filter,
            )
        },
        n_obs=2, 
        n_action=16,  # match action_horizon in alg.action_head
        augment_kwargs=dict(scale_range=(0.85, 1.0), aspect_ratio_range=(0.9, 1.1)),  # img random crop + slight squish/stretch
        shuffle_size=100000,
        batch_size=256,
        recompute_statistics=False,
        cache=True,
        prefetch=tf.data.AUTOTUNE,
    )

    alg = ModuleSpec.create(  # define encoders
        BehaviorCloning,
        observation_encoder=ModuleSpec.create(
            MultiEncoder,
            encoders={
            "observation->image->agent": ModuleSpec.create(ResNet18, num_kp=64),
            "observation->state": None,
            },
            trunk=ModuleSpec.create(
                Concatenate, model=ModuleSpec.create(MLP, [1024, 512, 512], activate_final=False), 
                flatten_time=True
            ),
        ),
        action_head=ModuleSpec.create(
            DDPMActionHead,
            model=ModuleSpec.create(
                ConditionalUnet1D, down_features=(256, 512, 1024), mid_layers=2, time_features=256, kernel_size=5
            ),
            clip_sample=1.0,
            timesteps=100, 
            variance_type="fixed_small",
            action_dim=44, 
            action_horizon=16,
            num_noise_samples=4,
        ),
        action_groups={
            "left_hand": (0, 16),
            "right_hand": (16, 32),
            "left_arm": (32, 38),
            "right_arm": (38, 44),
        },
    )

    lr_schedule = ModuleSpec.create(
        optax.warmup_cosine_decay_schedule, 
        init_value=1e-6, 
        peak_value=1e-4, 
        warmup_steps=1000, 
        decay_steps=200000, 
        end_value=1e-6,
    )
    optimizer = ModuleSpec.create(optax.adamw, weight_decay=1e-5)

    return ConfigDict(
        dict(
            structure=structure,
            alg=alg,
            dataloader=dataloader,
            optimizer=optimizer,
            lr_schedule=lr_schedule,
            steps=200000,
            log_freq=500,
            val_freq=5000,
            save_freq=25000,
            val_steps=25,
            exec_horizon=8,
            seed=seed,
            train_probe_steps=4,
        )
    )
