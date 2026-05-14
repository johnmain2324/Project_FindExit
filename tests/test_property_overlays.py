"""Property-based tests for UI overlay functions.

Tests Properties 23 and 24 from the design document.
"""

from hypothesis import given, strategies as st

from smart_evacuation.ui.overlays import risk_to_color, calculate_escape_time


# ── Property 23: Heatmap color maps risk score to correct gradient position ───
# For any risk score in [0.0, 1.0], the heatmap color function returns a color
# on the green→yellow→red gradient where 0.0 maps to green, 0.5 maps to yellow,
# and 1.0 maps to red, with linear interpolation between.
#
# **Validates: Requirements 10.3**


@given(risk=st.floats(min_value=0.0, max_value=1.0))
def test_risk_to_color_returns_valid_rgb(risk: float):
    """Each channel of the returned color is in [0, 255]."""
    r, g, b = risk_to_color(risk)
    assert 0 <= r <= 255
    assert 0 <= g <= 255
    assert 0 <= b <= 255


@given(risk=st.floats(min_value=0.0, max_value=1.0))
def test_risk_to_color_blue_channel_always_zero(risk: float):
    """The blue channel is always 0 on the green→yellow→red gradient."""
    _, _, b = risk_to_color(risk)
    assert b == 0


@given(risk=st.floats(min_value=0.0, max_value=0.5))
def test_risk_to_color_green_to_yellow_range(risk: float):
    """In [0.0, 0.5], green channel stays at 255 and red increases from 0 to 255."""
    r, g, _ = risk_to_color(risk)
    assert g == 255
    # Red should be proportional: at risk=0 → 0, at risk=0.5 → 255
    expected_r = int(255 * (risk / 0.5))
    assert abs(r - expected_r) <= 1  # Allow rounding tolerance


@given(risk=st.floats(min_value=0.5, max_value=1.0))
def test_risk_to_color_yellow_to_red_range(risk: float):
    """In [0.5, 1.0], red channel stays at 255 and green decreases from 255 to 0."""
    r, g, _ = risk_to_color(risk)
    assert r == 255
    # Green should be proportional: at risk=0.5 → 255, at risk=1.0 → 0
    t = (risk - 0.5) / 0.5
    expected_g = int(255 * (1.0 - t))
    assert abs(g - expected_g) <= 1  # Allow rounding tolerance


def test_risk_to_color_anchor_points():
    """Verify exact anchor points: 0.0→green, 0.5→yellow, 1.0→red."""
    assert risk_to_color(0.0) == (0, 255, 0)
    assert risk_to_color(0.5) == (255, 255, 0)
    assert risk_to_color(1.0) == (255, 0, 0)


@given(risk=st.floats(min_value=0.0, max_value=1.0))
def test_risk_to_color_monotonic_red_channel(risk: float):
    """Red channel is monotonically non-decreasing as risk increases."""
    r1, _, _ = risk_to_color(risk)
    # Check a slightly higher risk
    higher = min(1.0, risk + 0.01)
    r2, _, _ = risk_to_color(higher)
    assert r2 >= r1


@given(risk=st.floats(min_value=0.0, max_value=1.0))
def test_risk_to_color_monotonic_green_channel(risk: float):
    """Green channel is monotonically non-increasing as risk increases."""
    _, g1, _ = risk_to_color(risk)
    higher = min(1.0, risk + 0.01)
    _, g2, _ = risk_to_color(higher)
    assert g2 <= g1


# ── Property 24: Escape time calculation correctness ──────────────────────────
# For any set of active agents with paths and speeds, the estimated escape time
# equals max(path_length / speed) across all active agents.
#
# **Validates: Requirements 11.3**


class MockAgent:
    """Minimal agent-like object for testing."""

    def __init__(self, path_length: int, speed: float, evacuated: bool = False):
        self.path = [(0, i) for i in range(path_length)]
        self.speed = speed
        self.evacuated = evacuated


@given(
    path_lengths=st.lists(
        st.integers(min_value=0, max_value=100), min_size=1, max_size=20
    ),
    speeds=st.lists(
        st.floats(min_value=0.1, max_value=10.0), min_size=1, max_size=20
    ),
)
def test_escape_time_equals_max_path_over_speed(
    path_lengths: list, speeds: list
):
    """Escape time equals max(path_length / speed) across all active agents."""
    # Ensure same length
    n = min(len(path_lengths), len(speeds))
    path_lengths = path_lengths[:n]
    speeds = speeds[:n]

    agents = [MockAgent(pl, sp) for pl, sp in zip(path_lengths, speeds)]

    result = calculate_escape_time(agents)

    # Compute expected
    expected = 0.0
    for pl, sp in zip(path_lengths, speeds):
        if pl > 0 and sp > 0:
            expected = max(expected, pl / sp)

    assert abs(result - expected) < 1e-9


@given(
    path_lengths=st.lists(
        st.integers(min_value=0, max_value=100), min_size=0, max_size=10
    ),
    speeds=st.lists(
        st.floats(min_value=0.1, max_value=10.0), min_size=0, max_size=10
    ),
)
def test_escape_time_ignores_evacuated_agents(path_lengths: list, speeds: list):
    """Evacuated agents are not considered in escape time calculation."""
    n = min(len(path_lengths), len(speeds))
    path_lengths = path_lengths[:n]
    speeds = speeds[:n]

    # All agents evacuated
    agents = [MockAgent(pl, sp, evacuated=True) for pl, sp in zip(path_lengths, speeds)]

    result = calculate_escape_time(agents)
    assert result == 0.0


@given(
    path_lengths=st.lists(
        st.integers(min_value=1, max_value=50), min_size=1, max_size=10
    ),
    speeds=st.lists(
        st.floats(min_value=0.1, max_value=5.0), min_size=1, max_size=10
    ),
)
def test_escape_time_non_negative(path_lengths: list, speeds: list):
    """Escape time is always non-negative."""
    n = min(len(path_lengths), len(speeds))
    agents = [MockAgent(pl, sp) for pl, sp in zip(path_lengths[:n], speeds[:n])]

    result = calculate_escape_time(agents)
    assert result >= 0.0


def test_escape_time_empty_agents():
    """Empty agent list returns 0.0."""
    assert calculate_escape_time([]) == 0.0


def test_escape_time_agents_with_no_path():
    """Agents with empty paths return 0.0 escape time."""
    agents = [MockAgent(0, 1.0), MockAgent(0, 2.0)]
    assert calculate_escape_time(agents) == 0.0
