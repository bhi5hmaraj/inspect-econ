import pytest
from pilot_data import pilot_dir


@pytest.fixture(scope="session")
def pilot_episodes(tmp_path_factory):
    """Both pilot arms converted once per session, with .eval logs written."""
    from inspect_econ.adapters.coffeebench import convert

    return {
        arm: convert(pilot_dir(arm), out_dir=tmp_path_factory.mktemp(arm))
        for arm in ("advisory", "binding")
    }
