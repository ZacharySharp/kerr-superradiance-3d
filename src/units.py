"""Scale-invariant Maxwell unit utilities (normalized c = eps0 = mu0 = 1).

Conventions:
    - Speed of light c = 1, vacuum permittivity eps0 = 1, vacuum permeability mu0 = 1,
      vacuum impedance eta0 = sqrt(mu0 / eps0) = 1.
    - Time-harmonic convention: e^{+i * omega * t} (d/dt -> +i * omega).
    - Normalized angular frequency omega = k0 = 2 * pi / lambda0.
    - Passive lossy permittivity: eps_complex = eps_r - 1j * sigma_norm / omega.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TypeVar

# Exact SI physical constants (CODATA 2018/2022)
C0: float = 299_792_458.0  # m / s (exact)
MU0: float = 4.0e-7 * math.pi  # H / m
EPS0: float = 1.0 / (MU0 * C0 * C0)  # F / m, guarantees 1 / sqrt(EPS0 * MU0) == C0
ETA0: float = MU0 * C0  # Ohm (~376.730313668 Ohm)

TNum = TypeVar("TNum", float, complex)


def wavelength_to_omega(wavelength: float):
    """Convert normalized vacuum wavelength lambda0 to angular frequency omega = 2*pi/lambda0."""
    if isinstance(wavelength, (int, float)) and wavelength <= 0:
        raise ValueError(f"wavelength must be positive, got {wavelength}")
    return (2.0 * math.pi) / wavelength


def omega_to_wavelength(omega: float):
    """Convert normalized angular frequency omega to vacuum wavelength lambda0 = 2*pi/omega."""
    if isinstance(omega, (int, float)) and omega <= 0:
        raise ValueError(f"omega must be positive, got {omega}")
    return (2.0 * math.pi) / omega


def frequency_to_omega(freq_norm: float):
    """Convert normalized frequency f_norm = c / lambda0 = 1 / lambda0 to omega = 2*pi*f_norm."""
    if isinstance(freq_norm, (int, float)) and freq_norm <= 0:
        raise ValueError(f"freq_norm must be positive, got {freq_norm}")
    return 2.0 * math.pi * freq_norm


def omega_to_frequency(omega: float):
    """Convert normalized angular frequency omega to normalized frequency f_norm = omega / (2*pi)."""
    if isinstance(omega, (int, float)) and omega <= 0:
        raise ValueError(f"omega must be positive, got {omega}")
    return omega / (2.0 * math.pi)


def refractive_index_to_eps(n, mu=1.0):
    """Convert refractive index n (possibly complex) to relative permittivity eps = n^2 / mu."""
    return (n * n) / mu


def eps_to_refractive_index(eps, mu=1.0):
    """Convert relative permittivity eps and permeability mu to refractive index n = sqrt(eps * mu)."""
    prod = eps * mu
    if isinstance(prod, (int, float)) and prod >= 0:
        return math.sqrt(prod)
    if isinstance(prod, complex):
        import cmath

        return cmath.sqrt(prod)
    return prod ** 0.5


@dataclass(frozen=True)
class PhysicalScale:
    """Mapping between normalized Maxwell units (c=eps0=mu0=1) and SI physical units.

    A normalized length L_norm corresponds to L_SI = L_norm * length_unit_m [meters].
    Normalized time t_norm corresponds to t_SI = t_norm * (length_unit_m / C0) [seconds].
    Normalized angular frequency omega_norm corresponds to:
        omega_SI = omega_norm * C0 / length_unit_m [rad/s]
        f_SI     = omega_norm * C0 / (2 * pi * length_unit_m) [Hz]
    """

    length_unit_m: float
    name: str = "custom"

    def __post_init__(self) -> None:
        if self.length_unit_m <= 0 or not math.isfinite(self.length_unit_m):
            raise ValueError(
                f"length_unit_m must be finite and positive, got {self.length_unit_m}"
            )

    @classmethod
    def from_wavelength(
        cls,
        wavelength_m: float,
        normalized_wavelength: float = 1.0,
        name: str = "",
    ) -> PhysicalScale:
        """Construct a PhysicalScale where normalized_wavelength equals wavelength_m in SI."""
        if wavelength_m <= 0 or normalized_wavelength <= 0:
            raise ValueError("wavelength_m and normalized_wavelength must be positive")
        length_unit = wavelength_m / normalized_wavelength
        label = name or f"lambda={wavelength_m:.3e}m"
        return cls(length_unit_m=length_unit, name=label)

    @classmethod
    def from_frequency(
        cls,
        frequency_hz: float,
        normalized_wavelength: float = 1.0,
        name: str = "",
    ) -> PhysicalScale:
        """Construct a PhysicalScale where normalized_wavelength corresponds to frequency_hz in SI."""
        if frequency_hz <= 0 or normalized_wavelength <= 0:
            raise ValueError("frequency_hz and normalized_wavelength must be positive")
        wavelength_m = C0 / frequency_hz
        length_unit = wavelength_m / normalized_wavelength
        label = name or f"f={frequency_hz:.3e}Hz"
        return cls(length_unit_m=length_unit, name=label)

    @property
    def time_unit_s(self) -> float:
        """SI duration [s] corresponding to 1 normalized time unit."""
        return self.length_unit_m / C0

    @property
    def frequency_unit_hz(self) -> float:
        """SI frequency [Hz] corresponding to normalized frequency f_norm = 1 (lambda_norm = 1)."""
        return C0 / self.length_unit_m

    @property
    def omega_unit_rad_s(self) -> float:
        """SI angular frequency [rad/s] corresponding to omega_norm = 1."""
        return C0 / self.length_unit_m

    # --- Length / coordinate / pixel size conversions ---

    def length_to_si(self, length_norm):
        """Convert normalized length or coordinate array to meters."""
        return length_norm * self.length_unit_m

    def length_from_si(self, length_m):
        """Convert SI length [m] or coordinate array to normalized units."""
        return length_m / self.length_unit_m

    def pixel_size_to_si(self, dx_norm):
        """Convert normalized Yee cell size dx to SI meters."""
        return dx_norm * self.length_unit_m

    def pixel_size_from_si(self, dx_m):
        """Convert SI Yee cell size [m] to normalized units."""
        return dx_m / self.length_unit_m

    @staticmethod
    def dx_for_resolution(
        pixels_per_wavelength: float,
        normalized_wavelength: float = 1.0,
    ) -> float:
        """Compute normalized grid spacing dx for a target pixels-per-wavelength resolution."""
        if pixels_per_wavelength <= 0 or normalized_wavelength <= 0:
            raise ValueError("pixels_per_wavelength and normalized_wavelength must be positive")
        return normalized_wavelength / pixels_per_wavelength

    # --- Wavelength / frequency / time conversions ---

    def wavelength_to_si(self, wavelength_norm):
        """Convert normalized vacuum wavelength to SI meters."""
        return wavelength_norm * self.length_unit_m

    def wavelength_from_si(self, wavelength_m):
        """Convert SI vacuum wavelength [m] to normalized units."""
        return wavelength_m / self.length_unit_m

    def omega_to_hz(self, omega_norm):
        """Convert normalized angular frequency omega to SI frequency [Hz]."""
        return (omega_norm / (2.0 * math.pi)) * (C0 / self.length_unit_m)

    def hz_to_omega(self, freq_hz):
        """Convert SI frequency [Hz] to normalized angular frequency omega."""
        return 2.0 * math.pi * freq_hz * self.length_unit_m / C0

    def omega_to_rad_s(self, omega_norm):
        """Convert normalized angular frequency omega to SI angular frequency [rad/s]."""
        return omega_norm * (C0 / self.length_unit_m)

    def rad_s_to_omega(self, omega_rad_s):
        """Convert SI angular frequency [rad/s] to normalized angular frequency omega."""
        return omega_rad_s * (self.length_unit_m / C0)

    def time_to_si(self, t_norm):
        """Convert normalized time to SI seconds."""
        return t_norm * self.time_unit_s

    def time_from_si(self, t_s):
        """Convert SI seconds to normalized time."""
        return t_s / self.time_unit_s

    # --- Material & electromagnetic parameter conversions ---

    @staticmethod
    def permittivity_to_si(eps_r):
        """Convert relative permittivity eps_r to SI permittivity [F/m]."""
        return eps_r * EPS0

    @staticmethod
    def permittivity_from_si(eps_si):
        """Convert SI permittivity [F/m] to relative permittivity eps_r."""
        return eps_si / EPS0

    @staticmethod
    def permeability_to_si(mu_r):
        """Convert relative permeability mu_r to SI permeability [H/m]."""
        return mu_r * MU0

    @staticmethod
    def permeability_from_si(mu_si):
        """Convert SI permeability [H/m] to relative permeability mu_r."""
        return mu_si / MU0

    @staticmethod
    def impedance_to_si(z_norm):
        """Convert normalized impedance (eta0 = 1) to SI Ohms."""
        return z_norm * ETA0

    @staticmethod
    def impedance_from_si(z_ohm):
        """Convert SI impedance [Ohm] to normalized impedance (eta0 = 1)."""
        return z_ohm / ETA0

    def conductivity_from_si(self, sigma_si):
        """Convert SI electric conductivity [S/m] to normalized conductivity sigma_norm.

        Satisfies sigma_norm / omega_norm == sigma_si / (omega_si * EPS0).
        """
        return sigma_si * ETA0 * self.length_unit_m

    def conductivity_to_si(self, sigma_norm):
        """Convert normalized conductivity sigma_norm to SI conductivity [S/m]."""
        return sigma_norm / (ETA0 * self.length_unit_m)

    def complex_permittivity(
        self,
        eps_r,
        sigma_si=0.0,
        omega_norm: float | None = None,
        freq_hz: float | None = None,
    ):
        """Compute complex relative permittivity under e^{+i*omega*t} convention:
        eps_tilde = eps_r - 1j * sigma_norm / omega_norm.
        """
        if omega_norm is None:
            if freq_hz is None:
                raise ValueError("Provide either omega_norm or freq_hz")
            omega_norm = self.hz_to_omega(freq_hz)
        if isinstance(omega_norm, (int, float)) and omega_norm <= 0:
            raise ValueError(f"omega_norm must be positive, got {omega_norm}")
        sigma_norm = self.conductivity_from_si(sigma_si)
        return eps_r - 1j * (sigma_norm / omega_norm)


# Standard reference physical scales across electromagnetic regimes
OPTICAL_1550NM: PhysicalScale = PhysicalScale.from_wavelength(
    1550e-9, normalized_wavelength=1.0, name="optical_1550nm"
)
MICRON_SCALE: PhysicalScale = PhysicalScale(
    length_unit_m=1e-6, name="micron"
)
THZ_1THZ: PhysicalScale = PhysicalScale.from_frequency(
    1.0e12, normalized_wavelength=1.0, name="thz_1thz"
)
RF_10GHZ: PhysicalScale = PhysicalScale.from_frequency(
    10.0e9, normalized_wavelength=1.0, name="rf_10ghz"
)
