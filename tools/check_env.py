"""Assert the environment. A wrong MuJoCo version raises no exception by itself, so this makes it raise."""

from __future__ import annotations

import importlib.metadata as md

REQUIRED_MUJOCO = "3.3.7"


class EnvironmentMismatch(RuntimeError):
    """The environment is not the one required."""


def installed_version(package: str) -> str:
    """Return the installed version. Raises PackageNotFoundError if the package is not installed.

    Not wrapped in try/except (zero-fallback): if "not installed" were returned as a string,
    that string would later be treated as a version.
    """
    return md.version(package)


def check_mujoco(required: str, actual: str) -> str:
    """Raise if the version differs. No default arguments (zero-fallback)."""
    if actual != required:
        raise EnvironmentMismatch(
            f"mujoco {actual} is installed. The required version is pinned to {required}. "
            "The pin exists because the collision-detection fixes in 3.4.0 to 3.8.x break the saved "
            "initial states of LIBERO: no exception is raised and only the success rate drops. "
            "This assertion keeps unverified versions out."
        )
    return actual


def runtime_mujoco_version() -> str:
    """Return the version that `import` actually loads.

    importlib.metadata is pip's bookkeeping, not the module that gets loaded: an old .dist-info
    earlier on sys.path would pass while disagreeing with the real module. That is why
    `mujoco.__version__` is read.
    The import is done only here (zero-fallback): requiring mujoco at module load time would
    make this module itself unimportable on a development machine without mujoco, such as macOS.
    """
    import mujoco

    return mujoco.__version__


def report() -> None:
    """Call at start-up. Either fails, or records the versions and passes."""
    mujoco_version = check_mujoco(REQUIRED_MUJOCO, runtime_mujoco_version())
    print(f"mujoco  {mujoco_version}  (required {REQUIRED_MUJOCO})")
    print(f"lerobot {installed_version('lerobot')}")


if __name__ == "__main__":
    report()
