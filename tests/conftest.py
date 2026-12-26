import numpy as np
import pytest

from eonpost.model import Frame, Mesh


@pytest.fixture
def tetra():
    x = np.vstack((np.zeros(3), np.eye(3)))
    return Mesh(
        x,
        np.array([11, 22, 33, 44]),
        {10: np.array([[0, 1, 2, 3]])},
        np.array([100]),
        np.array([7]),
        True,
    )


@pytest.fixture
def swirl(tetra):
    x = tetra.reference
    return Frame(
        tetra,
        x,
        np.column_stack((-3 * x[:, 1], 3 * x[:, 0], np.full(4, 2.0))),
        10 + x[:, 0],
        False,
        1,
        4,
    )
