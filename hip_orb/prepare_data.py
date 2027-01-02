"""Backwards-compatibility re-export shim for `hip_orb.training.prepare_data`."""

from hip_orb.training.prepare_data import *  # noqa: F401,F403

if __name__ == "__main__":
    from hip_orb.training.prepare_data import main

    main()
