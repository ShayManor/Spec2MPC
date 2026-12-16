"""BiGym bimanual mobile-humanoid manipulation tasks (humanoid family): coverage only, no cards.

Source: <ASSET_ROOT>/src/bigym (github chernyadev/bigym, Apache-2.0; prop meshes CC BY 4.0 and others, see its
3D_MODELS_ATTRIBUTION). Its robot is Unitree H1 with two grippers, so every task that matches a HumanoidBench task
kind on H1 is dropped (heldout_overlap; cupboards, drawers, reach, box and cup storage, groceries, and the hob
tasks, which match HumanoidBench's cabinet, reach, package, bookshelf and kitchen tasks). The rest have no core-env
scene: BiGym pins mujoco 3.1.5, numpy 1.26 and a forked gymnasium, and assembles its kitchens at runtime with mojo,
so they would need their own simulator env, which this task may not add. available() is False and cards() raises.
"""
from __future__ import annotations

from spec2mpc.core import TaskCard
from spec2mpc.tasks.sources import Translation, write_coverage
from spec2mpc.tasks.sources import _legged as L
from spec2mpc.tasks.sources import _nav as N

SOURCE = "bigym"
ROOT = N.ASSET_ROOT / "src" / "bigym"
LICENSES = {"code": "Apache-2.0", "assets": "CC BY 4.0 and others (3D_MODELS_ATTRIBUTION)"}
ROBOT = "H1"

# task -> HumanoidBench-rule kind (bigym/envs/*.py)
KINDS: dict[str, str] = {
    **{t: "cabinet" for t in ("DrawerTopOpen", "DrawerTopClose", "DrawersAllOpen", "DrawersAllClose",
                              "WallCupboardOpen", "WallCupboardClose", "CupboardsOpenAll", "CupboardsCloseAll",
                              "PutCups", "TakeCups", "StoreKitchenware", "GroceriesStoreLower")},
    "GroceriesStoreUpper": "bookshelf", "StoreBox": "bookshelf", "PickBox": "package",
    **{t: "reach" for t in ("ReachTarget", "ReachTargetSingle", "ReachTargetDual")},
    **{t: "kitchen" for t in ("SaucepanToHob", "ToastSandwich", "FlipSandwich", "RemoveSandwich")},
    **{t: "dishwasher" for t in ("DishwasherOpen", "DishwasherClose", "DishwasherCloseTrays", "DishwasherOpenTrays",
                                 "DishwasherUnloadCutlery", "DishwasherUnloadCutleryLong", "DishwasherLoadCutlery",
                                 "DishwasherUnloadPlates", "DishwasherUnloadPlatesLong", "DishwasherLoadPlates",
                                 "DishwasherUnloadCups", "DishwasherUnloadCupsLong", "DishwasherLoadCups")},
    "MovePlate": "plates", "MoveTwoPlates": "plates", "FlipCup": "flip", "FlipCutlery": "flip",
    "StackBlocks": "stack",
}
NO_SIM = "no_simulator: needs mujoco 3.1.5, numpy 1.26, forked gymnasium and mojo (no core-env scene)"


def available() -> bool:
    return False  # no core-env scene and no BiGym simulator env


def skipped() -> dict[str, str]:
    return {t: (f"heldout_overlap: {ROBOT} {k} duplicates a HumanoidBench task"
                if L.source_is_hb_robot(ROBOT) and k in L.HB_OVERLAP else NO_SIM) for t, k in KINDS.items()}


def translations() -> list[Translation]:
    return []


def coverage() -> dict:
    return write_coverage(SOURCE, sorted(KINDS), [], skipped(), {"licenses": LICENSES, "source_present":
                                                                 ROOT.exists()})


def cards(n: int, seed: int) -> list[TaskCard]:
    raise RuntimeError("bigym: no translated tasks (see the module docstring)")
