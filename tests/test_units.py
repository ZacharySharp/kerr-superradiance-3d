"""Verification tests for scale-invariant Maxwell units in src/units.py."""

import math
import numpy as np
import pytest

from src.units import (
    C0,
    EPS0,
    ETA0,
    MICRON_SCALE,
    MU0,
    OPTICAL_1550NM,
    RF_10GHZ,
    THZ_1THZ,
    PhysicalScale,
    eps_to_refractive_index,
    frequency_to_omega,
    omega_to_frequency,
    omega_to_wavelength,
    refractive_index_to_eps,
    wavelength_to_omega,
)


def test_si_constants_consistency():
    assert math.isclose(1.0 / math.sqrt(EPS0 * MU0), C0, rel_tol=1e-14)
    assert math.isclose(math.sqrt(MU0 / EPS0), ETA0, rel_tol=1e-14)


def test_normalized_frequency_wavelength_round_trip():
    for lam in [0.5, 1.0, 1.55, 10.0]:
        omega = wavelength_to_omega(lam)
        assert math.isclose(omega, 2.0 * math.pi / lam, rel_tol=1e-15)
        assert math.isclose(omega_to_wavelength(omega), lam, rel_tol=1e-15)

        f_norm = omega_to_frequency(omega)
        assert math.isclose(f_norm, 1.0 / lam, rel_tol=1e-15)
        assert math.isclose(frequency_to_omega(f_norm), omega, rel_tol=1e-15)

    with pytest.raises(ValueError):
        wavelength_to_omega(0.0)
    with pytest.raises(ValueError):
        omega_to_wavelength(-1.0)
    with pytest.raises(ValueError):
        frequency_to_omega(0.0)
    with pytest.raises(ValueError):
        omega_to_frequency(-0.5)


def test_refractive_index_and_permittivity_round_trip():
    n_si = 3.48
    eps_si = refractive_index_to_eps(n_si)
    assert math.isclose(eps_si, n_si**2, rel_tol=1e-15)
    assert math.isclose(eps_to_refractive_index(eps_si), n_si, rel_tol=1e-15)

    # Lossy medium under e^{+i*omega*t} convention: n = n' - i*k => Im(eps) <= 0
    n_lossy = 3.5 - 0.1j
    eps_lossy = refractive_index_to_eps(n_lossy)
    assert eps_lossy.imag < 0.0
    n_rec = eps_to_refractive_index(eps_lossy)
    assert abs(n_rec - n_lossy) < 1e-14


@pytest.mark.parametrize(
    "scale,expected_lambda_m,expected_freq_hz",
    [
        (OPTICAL_1550NM, 1550e-9, C0 / 1550e-9),
        (THZ_1THZ, C0 / 1.0e12, 1.0e12),
        (RF_10GHZ, C0 / 10.0e9, 10.0e9),
    ],
)
def test_standard_regime_scales_and_round_trips(
    scale: PhysicalScale, expected_lambda_m: float, expected_freq_hz: float
):
    omega_norm = wavelength_to_omega(1.0)
    assert math.isclose(scale.wavelength_to_si(1.0), expected_lambda_m, rel_tol=1e-14)
    assert math.isclose(scale.wavelength_from_si(expected_lambda_m), 1.0, rel_tol=1e-14)
    assert math.isclose(scale.omega_to_hz(omega_norm), expected_freq_hz, rel_tol=1e-14)
    assert math.isclose(scale.hz_to_omega(expected_freq_hz), omega_norm, rel_tol=1e-14)

    omega_si = 2.0 * math.pi * expected_freq_hz
    assert math.isclose(scale.omega_to_rad_s(omega_norm), omega_si, rel_tol=1e-14)
    assert math.isclose(scale.rad_s_to_omega(omega_si), omega_norm, rel_tol=1e-14)

    dx_norm = PhysicalScale.dx_for_resolution(20.0, normalized_wavelength=1.0)
    assert math.isclose(dx_norm, 0.05, rel_tol=1e-15)
    dx_m = scale.pixel_size_to_si(dx_norm)
    assert math.isclose(dx_m, expected_lambda_m / 20.0, rel_tol=1e-14)
    assert math.isclose(scale.pixel_size_from_si(dx_m), dx_norm, rel_tol=1e-14)

    coords_norm = np.linspace(-2.5, 2.5, 11)
    coords_si = scale.length_to_si(coords_norm)
    assert np.allclose(scale.length_from_si(coords_si), coords_norm, rtol=1e-14, atol=0.0)

    t_norm = 3.25
    t_si = scale.time_to_si(t_norm)
    assert math.isclose(t_si, t_norm * scale.length_unit_m / C0, rel_tol=1e-14)
    assert math.isclose(scale.time_from_si(t_si), t_norm, rel_tol=1e-14)

    sigma_si = 100.0  # S/m
    sigma_norm = scale.conductivity_from_si(sigma_si)
    assert math.isclose(scale.conductivity_to_si(sigma_norm), sigma_si, rel_tol=1e-14)

    eps_complex = scale.complex_permittivity(eps_r=4.0, sigma_si=sigma_si, omega_norm=omega_norm)
    expected_imag = -sigma_si / (omega_si * EPS0)
    assert math.isclose(eps_complex.real, 4.0, rel_tol=1e-14)
    assert math.isclose(eps_complex.imag, expected_imag, rel_tol=1e-13)
    assert eps_complex.imag < 0.0

    eps_via_freq = scale.complex_permittivity(eps_r=4.0, sigma_si=sigma_si, freq_hz=expected_freq_hz)
    assert abs(eps_via_freq - eps_complex) < 1e-14


def test_material_and_impedance_si_round_trips():
    assert math.isclose(PhysicalScale.permittivity_from_si(PhysicalScale.permittivity_to_si(12.0)), 12.0, rel_tol=1e-15)
    assert math.isclose(PhysicalScale.permeability_from_si(PhysicalScale.permeability_to_si(2.5)), 2.5, rel_tol=1e-15)
    assert math.isclose(PhysicalScale.impedance_from_si(PhysicalScale.impedance_to_si(0.5)), 0.5, rel_tol=1e-15)

    custom = PhysicalScale.from_wavelength(1.55e-6, normalized_wavelength=1.55, name="micron_1550")
    assert math.isclose(custom.length_unit_m, MICRON_SCALE.length_unit_m, rel_tol=1e-14)
    assert math.isclose(custom.wavelength_to_si(1.55), 1.55e-6, rel_tol=1e-14)
