from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class Config:
    model: str
    depth: int = 50
    width: int = 64
    pool: str = "avg"
    pretrained: bool = True
    image_size: int = 224
    augmentation: bool = True
    optimizer: str = "momentum"
    momentum: float = 0.9
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    epochs: int = 20
    batch_size: int = 32
    aux_weight: float = 0.3
    seed: int = 42
    lr_schedule: str = "constant"
    class_weight_power: float = 0.0
    head_dropout: Optional[float] = None
    early_stop_patience: int = 0
    framing_augmentation: bool = False
    backbone_lr_scale: float = 1.0
    freeze_backbone: bool = False


BASELINES = {name: Config(model=name) for name in ("resnet", "googlenet")}
COMMON_ABLATIONS = {
    "lr_0_0003": {"learning_rate": 0.0003},
    "lr_0_003": {"learning_rate": 0.003},
    "adam": {"optimizer": "adam"},
    "epochs_40": {"epochs": 40},
    "no_aug": {"augmentation": False},
    "cosine": {"lr_schedule": "cosine"},
    "class_weight_sqrt": {"class_weight_power": 0.5},
    "framing_aug": {"framing_augmentation": True},
    "backbone_lr_0_1": {"backbone_lr_scale": 0.1},
    "freeze_backbone": {"freeze_backbone": True},
}
ADAM_RATES = {"adam_lr_0_0001": 0.0001, "adam_lr_0_0003": 0.0003}
DEFERRED_COMMON = {
    "batch_16": {"batch_size": 16},
    "batch_64": {"batch_size": 64},
    "pool_max": {"pool": "max"},
    "decay_0_001": {"weight_decay": 0.001},
    "head_dropout_0_2": {"head_dropout": 0.2},
}
DEFERRED_MODEL = {
    "resnet": {"depth_101": {"depth": 101}},
    "googlenet": {"no_aux": {"aux_weight": 0.0}},
}
EXPERIMENTS = {}
REFERENCES = {}
DEFERRED_EXPERIMENTS = set()
for model_name, baseline in BASELINES.items():
    EXPERIMENTS[f"{model_name}_baseline"] = baseline
    for suffix, overrides in COMMON_ABLATIONS.items():
        EXPERIMENTS[f"{model_name}_{suffix}"] = replace(baseline, **overrides)
    adam = f"{model_name}_adam"
    for suffix, rate in ADAM_RATES.items():
        name = f"{model_name}_{suffix}"
        EXPERIMENTS[name] = replace(EXPERIMENTS[adam], learning_rate=rate)
        REFERENCES[name] = adam
    for suffix, overrides in {**DEFERRED_COMMON, **DEFERRED_MODEL[model_name]}.items():
        name = f"{model_name}_{suffix}"
        EXPERIMENTS[name] = replace(baseline, **overrides)
        DEFERRED_EXPERIMENTS.add(name)

EXPERIMENTS["resnet_depth_18"] = replace(BASELINES["resnet"], depth=18)
EXPERIMENTS["resnet_framing_only"] = replace(
    BASELINES["resnet"], augmentation=False, framing_augmentation=True,
)
EXPERIMENTS["densenet_no_aug"] = replace(EXPERIMENTS["resnet_no_aug"], model="densenet", depth=121)
REFERENCES["densenet_no_aug"] = "resnet_no_aug"

SCRATCH_BASELINE = "resnet_scratch_width_64"
WIDE_SCRATCH = "resnet_scratch_width_128"
EXPERIMENTS[SCRATCH_BASELINE] = replace(BASELINES["resnet"], pretrained=False, learning_rate=0.01)
EXPERIMENTS[WIDE_SCRATCH] = replace(EXPERIMENTS[SCRATCH_BASELINE], width=128)
REFERENCES.update({SCRATCH_BASELINE: SCRATCH_BASELINE, WIDE_SCRATCH: SCRATCH_BASELINE})
DEFERRED_EXPERIMENTS.update((SCRATCH_BASELINE, WIDE_SCRATCH))


def reference_for(name):
    return REFERENCES.get(name, f"{EXPERIMENTS[name].model}_baseline")
