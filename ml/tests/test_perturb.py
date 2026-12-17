import numpy as np
import pytest

from cardiosense_ml.io.ecg import ECG, LEADS
from cardiosense_ml.perturb import PerturbError, apply, check_spec


def _ecg():
    t = np.arange(5000) / 500
    sig = np.stack([np.sin(2 * np.pi * 1.2 * t) * (0.5 + j / 24) for j in range(12)], axis=1).astype(np.float32)
    return ECG(signal=sig, fs=500.0, source="test")


def test_no_damage_returns_the_same_signal():
    e, spec = apply(_ecg(), {})
    assert spec == {} and np.allclose(e.signal, _ecg().signal)


def test_damage_is_deterministic_for_a_seed_and_differs_across_seeds():
    a, _ = apply(_ecg(), {"white_noise_mV": 0.2}, seed=1)
    b, _ = apply(_ecg(), {"white_noise_mV": 0.2}, seed=1)
    c, _ = apply(_ecg(), {"white_noise_mV": 0.2}, seed=2)
    assert np.array_equal(a.signal, b.signal) and not np.array_equal(a.signal, c.signal)


def test_leads_off_are_flat_and_missing_leads_are_not_recorded():
    e, spec = apply(_ecg(), {"leads_off": ["V4"], "leads_missing": ["V1", "V2"]})
    assert np.all(e.signal[:, LEADS.index("V4")] == 0)
    assert np.isnan(e.signal[:, LEADS.index("V1")]).all() and "V1" in e.missing
    assert spec == {"leads_off": ["V4"], "leads_missing": ["V1", "V2"]}


def test_arm_swap_inverts_lead_one():
    e, _ = apply(_ecg(), {"swap": "LA-RA"})
    assert np.allclose(e.signal[:, 0], -_ecg().signal[:, 0])


@pytest.mark.parametrize("bad", [{"wander_mV": 9}, {"white_noise_mV": -1}, {"leads_off": ["V9"]}, {"swap": "XX"},
                                 {"leads_missing": LEADS}])
def test_out_of_range_requests_are_refused(bad):
    with pytest.raises(PerturbError):
        check_spec(bad)
