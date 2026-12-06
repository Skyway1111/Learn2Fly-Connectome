"""Closed-loop embodiment: compound-eye arena, CX compass, appetitive foraging, and FlyGym 3D VNC bridge."""

from __future__ import annotations

import importlib

_EXPORTS: dict[str, str] = {
    "ArenaFlyState": "learn2fly.embodiment.arena",
    "ArenaWorld": "learn2fly.embodiment.arena",
    "AgencyRunResult": "learn2fly.embodiment.agency",
    "EmbodiedFly": "learn2fly.embodiment.arena",
    "EpisodeTrace": "learn2fly.embodiment.arena",
    "FoodPatch": "learn2fly.embodiment.arena",
    "MovingLoom": "learn2fly.embodiment.arena",
    "OdourPlume": "learn2fly.embodiment.arena",
    "build_natural_world": "learn2fly.embodiment.agency",
    "calibrate_compass": "learn2fly.embodiment.compass",
    "appetitive_plasticity_config": "learn2fly.embodiment.foraging",
    "calibrate_foraging": "learn2fly.embodiment.foraging",
    "load_agency_brain": "learn2fly.embodiment.agency",
    "rewire_connectome": "learn2fly.embodiment.agency",
    "run_unprompted_life": "learn2fly.embodiment.agency",
    "grow_homeostasis": "learn2fly.embodiment.development",
    "grow_visual_compass": "learn2fly.embodiment.development",
    "grow_vnc_reflexes": "learn2fly.embodiment.development",
    "LivingFlyTrace": "learn2fly.embodiment.living_fly",
    "BehaviorRow": "learn2fly.embodiment.behavior_check",
    "build_living_brain": "learn2fly.embodiment.living_fly",
    "render_3d_mujoco_video": "learn2fly.embodiment.living_fly",
    "render_petri_dish_html": "learn2fly.embodiment.living_fly",
    "run_petri_dish": "learn2fly.embodiment.living_fly",
    "CompoundEyeEncoder": "learn2fly.embodiment.flygym_bridge",
    "FlyGymBridge": "learn2fly.embodiment.flygym_bridge",
    "FlyGymConfig": "learn2fly.embodiment.flygym_bridge",
    "OdorPlume": "learn2fly.embodiment.flygym_bridge",
    "StepMetrics": "learn2fly.embodiment.flygym_bridge",
    "DNHybridController": "learn2fly.embodiment.vnc_locomotion",
    "MuscleActuator": "learn2fly.embodiment.vnc_locomotion",
    "VNCAtlas": "learn2fly.embodiment.vnc_locomotion",
    "calibrate_vnc": "learn2fly.embodiment.vnc_locomotion",
    "FlightAerodynamics": "learn2fly.embodiment.flight",
    "FlightAtlas": "learn2fly.embodiment.flight",
    "FlightCommand": "learn2fly.embodiment.flight",
    "FlightState": "learn2fly.embodiment.flight",
    "calibrate_flight": "learn2fly.embodiment.flight",
    "DomeOdourSource": "learn2fly.embodiment.flight_arena",
    "DomeWorld": "learn2fly.embodiment.flight_arena",
    "FlightTrace": "learn2fly.embodiment.flight_arena",
    "FlyingFly": "learn2fly.embodiment.flight_arena",
    "MovingObject3D": "learn2fly.embodiment.flight_arena",
    "export_dome_html": "learn2fly.embodiment.flight_arena",
    "fit_levy_exponent": "learn2fly.embodiment.flight_arena",
    "MuJoCoFly3D": "learn2fly.embodiment.mujoco_fly3d",
    "MuJoCoFly3DConfig": "learn2fly.embodiment.mujoco_fly3d",
    "Fly3DStepMetrics": "learn2fly.embodiment.mujoco_fly3d",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> object:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    return getattr(importlib.import_module(mod_name), name)
