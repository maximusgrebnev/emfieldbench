"""Physical constants: SI exactness and round-trip identities."""
from __future__ import annotations

import math

import pytest

from antfieldbench import constants


def test_c0_is_exact():
    assert constants.C0 == 299_792_458.0


def test_lambda_roundtrip():
    freq = 14.05e6
    assert math.isclose(constants.lambda0(freq) * freq, constants.C0, rel_tol=1e-12)


def test_k0_identity():
    freq = 28.4e6
    assert math.isclose(constants.k0(freq), 2.0 * math.pi / constants.lambda0(freq), rel_tol=1e-15)


def test_eta0_value():
    assert math.isclose(constants.ETA0, 376.730313412, rel_tol=1e-9)


def test_freq_from_lambda_roundtrip():
    freq = 14.2e6
    assert math.isclose(constants.freq_from_lambda(constants.lambda0(freq)), freq, rel_tol=1e-12)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_frequency_rejected(bad):
    with pytest.raises(ValueError):
        constants.lambda0(bad)
    with pytest.raises(ValueError):
        constants.k0(bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_length_rejected(bad):
    with pytest.raises(ValueError):
        constants.freq_from_lambda(bad)
