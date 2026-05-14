"""Property-based test for SimulationConfig validation (Property 25).

**Validates: Requirements 15.3**

Property 25: Configuration validation applies defaults for invalid values.
For any configuration value outside its documented valid range, the validation
function returns a warning message for that parameter.
"""

from hypothesis import given, settings, assume
from hypothesis import strategies as st

from smart_evacuation.core.config import SimulationConfig


# --- Valid range definitions ---
# Each entry: (field_name, min_val, max_val, default, is_int)
PARAM_RANGES = [
    ("rows", 5, 200, 25, True),
    ("cols", 5, 200, 40, True),
    ("fire_spread_speed", 1, 20, 3, True),
    ("fire_burn_probability", 0.0, 1.0, 0.3, False),
    ("fire_max_heat", 0.1, 10.0, 1.0, False),
    ("fire_heat_increment", 0.01, 1.0, 0.1, False),
    ("smoke_spread_rate_multiplier", 1.0, 10.0, 2.0, False),
    ("smoke_density_decay", 0.01, 1.0, 0.15, False),
    ("smoke_temperature_decay", 0.1, 50.0, 5.0, False),
    ("risk_fire_weight", 0.0, 1.0, 0.4, False),
    ("risk_smoke_weight", 0.0, 1.0, 0.3, False),
    ("risk_temperature_weight", 0.0, 1.0, 0.2, False),
    ("risk_movement_weight", 0.0, 1.0, 0.1, False),
    ("path_distance_weight", 0.0, 10.0, 1.0, False),
    ("path_risk_weight", 0.0, 20.0, 5.0, False),
    ("path_smoke_weight", 0.0, 20.0, 3.0, False),
    ("path_danger_threshold", 0.0, 1.0, 0.7, False),
    ("agent_max_count", 1, 1000, 200, True),
    ("agent_default_speed", 0.1, 5.0, 1.0, False),
    ("agent_congestion_capacity", 1, 20, 3, True),
    ("agent_congestion_penalty", 0.0, 10.0, 2.0, False),
    ("sensor_smoke_threshold", 0.0, 1.0, 0.3, False),
    ("sensor_heat_threshold", 30.0, 500.0, 60.0, False),
    ("sensor_influence_radius", 1, 10, 3, True),
    ("target_fps", 10, 120, 60, True),
    ("simulation_fps", 1, 60, 10, True),
    ("max_path_calc_ms", 1.0, 500.0, 50.0, False),
]


def _out_of_range_strategy(min_val, max_val, is_int):
    """Generate values strictly outside [min_val, max_val]."""
    if is_int:
        below = st.integers(max_value=int(min_val) - 1)
        above = st.integers(min_value=int(max_val) + 1)
    else:
        # Generate floats below min or above max
        below = st.floats(
            max_value=min_val,
            exclude_max=True,
            allow_nan=False,
            allow_infinity=False,
        )
        above = st.floats(
            min_value=max_val,
            exclude_min=True,
            allow_nan=False,
            allow_infinity=False,
        )
    return st.one_of(below, above)


def _in_range_strategy(min_val, max_val, is_int):
    """Generate values within [min_val, max_val]."""
    if is_int:
        return st.integers(min_value=int(min_val), max_value=int(max_val))
    else:
        return st.floats(
            min_value=min_val,
            max_value=max_val,
            allow_nan=False,
            allow_infinity=False,
        )


# Strategy that picks one parameter and generates an out-of-range value for it
@st.composite
def config_with_one_invalid_param(draw):
    """Generate a SimulationConfig with exactly one parameter out of range."""
    # Pick which parameter to make invalid
    idx = draw(st.integers(min_value=0, max_value=len(PARAM_RANGES) - 1))
    field_name, min_val, max_val, default, is_int = PARAM_RANGES[idx]

    # Generate an out-of-range value for the chosen parameter
    invalid_value = draw(_out_of_range_strategy(min_val, max_val, is_int))

    # Build config with all defaults except the invalid one
    kwargs = {field_name: invalid_value}
    config = SimulationConfig(**kwargs)
    return config, field_name


@st.composite
def config_with_all_valid_params(draw):
    """Generate a SimulationConfig with all parameters within valid ranges."""
    kwargs = {}
    for field_name, min_val, max_val, default, is_int in PARAM_RANGES:
        kwargs[field_name] = draw(_in_range_strategy(min_val, max_val, is_int))
    return SimulationConfig(**kwargs)


@st.composite
def config_with_multiple_invalid_params(draw):
    """Generate a SimulationConfig with a random subset of parameters out of range."""
    # Decide which parameters to make invalid (at least one)
    invalid_indices = draw(
        st.lists(
            st.integers(min_value=0, max_value=len(PARAM_RANGES) - 1),
            min_size=1,
            max_size=len(PARAM_RANGES),
            unique=True,
        )
    )

    kwargs = {}
    invalid_fields = set()
    for idx in invalid_indices:
        field_name, min_val, max_val, default, is_int = PARAM_RANGES[idx]
        kwargs[field_name] = draw(_out_of_range_strategy(min_val, max_val, is_int))
        invalid_fields.add(field_name)

    config = SimulationConfig(**kwargs)
    return config, invalid_fields


# --- Property Tests ---


@given(data=config_with_one_invalid_param())
@settings(max_examples=200)
def test_validate_returns_warning_for_out_of_range_param(data):
    """Property 25: For any single out-of-range parameter, validate() returns
    a warning mentioning that parameter.

    **Validates: Requirements 15.3**
    """
    config, invalid_field = data
    warnings = config.validate()

    # There must be at least one warning
    assert len(warnings) >= 1, (
        f"Expected warning for out-of-range '{invalid_field}', got no warnings"
    )

    # At least one warning must mention the invalid field name
    field_mentioned = any(invalid_field in w for w in warnings)
    assert field_mentioned, (
        f"Expected a warning mentioning '{invalid_field}', "
        f"but got warnings: {warnings}"
    )


@given(config=config_with_all_valid_params())
@settings(max_examples=200)
def test_validate_returns_no_warnings_for_valid_config(config):
    """Property 25 (inverse): For any configuration with all parameters within
    valid ranges, validate() returns no warnings.

    **Validates: Requirements 15.3**
    """
    warnings = config.validate()
    assert warnings == [], (
        f"Expected no warnings for valid config, got: {warnings}"
    )


@given(data=config_with_multiple_invalid_params())
@settings(max_examples=200)
def test_validate_returns_warning_for_each_invalid_param(data):
    """Property 25 (completeness): For any set of out-of-range parameters,
    validate() returns a warning for each one.

    **Validates: Requirements 15.3**
    """
    config, invalid_fields = data
    warnings = config.validate()

    # Must have at least as many warnings as invalid fields
    assert len(warnings) >= len(invalid_fields), (
        f"Expected at least {len(invalid_fields)} warnings, got {len(warnings)}"
    )

    # Each invalid field must be mentioned in at least one warning
    for field in invalid_fields:
        field_mentioned = any(field in w for w in warnings)
        assert field_mentioned, (
            f"Expected a warning mentioning '{field}', "
            f"but got warnings: {warnings}"
        )
