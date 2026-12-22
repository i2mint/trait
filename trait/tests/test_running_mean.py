"""Edge cases of ``running_mean_gen``: one-pass, short and small-integer inputs."""

import numpy as np
import pytest

from trait.util import running_mean_gen


@pytest.mark.parametrize("chk_step", [1, 2])
def test_one_pass_iterable_matches_list(chk_step):
    data = [1, 3, 5, 7, 9]
    assert list(running_mean_gen(iter(data), 2, chk_step=chk_step)) == list(
        running_mean_gen(data, 2, chk_step=chk_step)
    )


@pytest.mark.parametrize("chk_step", [1, 2])
@pytest.mark.parametrize("data", [[], [1], [1, 2]])
def test_input_shorter_than_window_yields_nothing(data, chk_step):
    assert list(running_mean_gen(data, 3, chk_step=chk_step)) == []


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16])
def test_small_integers_do_not_overflow(dtype):
    top = np.iinfo(dtype).max
    data = np.array([top] * 4, dtype=dtype)
    assert list(running_mean_gen(data, 2)) == [top] * 3


def test_pandas_objects_keep_working_with_a_step():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({0: [1, 2, 3, 4]})
    assert list(running_mean_gen(frame, 2, chk_step=2)) == [1.5, 3.5]
