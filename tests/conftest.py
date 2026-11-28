from hypothesis import HealthCheck, settings

# Deterministic example generation: a property failure reproduces on any machine.
settings.register_profile(
    "gauntlet",
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("gauntlet")
