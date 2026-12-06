"""Closed-loop embodiment: compound-eye rigid-body arena and 3D articulated FlyGym / MuJoCo bridge."""

from __future__ import annotations

import importlib

_EXPORTS: dict[str, str] = {
    "ArenaFlyState": "learn2fly.embodiment.arena",
    "ArenaWorld": "learn2fly.embodiment.arena",
    "EmbodiedFly": "learn2fly.embodiment.arena",
    "EpisodeTrace": "learn2fly.embodiment.arena",
    "FoodPatch": "learn2fly.embodiment.arena",
    "MovingLoom": "learn2fly.embodiment.arena",
    "OdourPlume": "learn2fly.embodiment.arena",
    "CompoundEyeEncoder": "learn2fly.embodiment.flygym_bridge",
    "FlyGymBridge": "learn2fly.embodiment.flygym_bridge",
    "FlyGymConfig": "learn2fly.embodiment.flygym_bridge",
    "OdorPlume": "learn2fly.embodiment.flygym_bridge",
    "StepMetrics": "learn2fly.embodiment.flygym_bridge",
    "DNHybridController": "learn2fly.embodiment.vnc_locomotion",
    "MuscleActuator": "learn2fly.embodiment.vnc_locomotion",
    "VNCAtlas": "learn2fly.embodiment.vnc_locomotion",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> object:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    return getattr(importlib.import_module(mod_name), name)
