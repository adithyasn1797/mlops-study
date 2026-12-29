import pytest

from pipelines.train_flow import decide_promotion


@pytest.mark.parametrize(
    ("new", "current", "same_libraries", "promote"),
    [
        (5.0, 6.0, True, True),  # better
        (6.0, 6.0, True, False),  # not better
        (6.03, 6.0, False, True),  # libraries changed, within 1%
        (6.2, 6.0, False, False),  # libraries changed, but clearly worse
    ],
)
def test_decide_promotion(new, current, same_libraries, promote):
    assert decide_promotion(new, current, same_libraries)[0] is promote
