"""pytest settings for the autostudy tests."""


def pytest_configure(config):
    """Register the "slow" marker used by the runner's real-Nkululeko test."""
    config.addinivalue_line(
        "markers", "slow: runs the real Nkululeko (about 15 seconds, no GPU)"
    )
