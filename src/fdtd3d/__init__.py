"""Full 3D Vector Yee FDTD engine under c=eps0=mu0=1 and e^{+i*omega*t}."""

from src.fdtd3d.cpml import CPMLParams3D, CPMLState3D
from src.fdtd3d.grid import (
    NPML3DSpec,
    YeeGrid3D,
    average_face_3d,
    average_staggered_3d,
    avg_x_3d_vjp,
    avg_y_3d_vjp,
    avg_z_3d_vjp,
    normalize_npml_3d,
)
from src.fdtd3d.monitors import (
    DFTMonitor3D,
    SliceRecorder3D,
    box_flux_3d,
    dipole_power_3d,
    ohmic_absorption_3d,
    plane_flux_3d,
)
from src.fdtd3d.solver import FDTD3DSolver, MaterialSpec3D, Monitor3DLike, Source3DLike
from src.fdtd3d.stiffness_ade import BBox3D, EnergyBox3D, StiffnessADE3D
from src.fdtd3d.sources import (
    CWSource,
    GaussianBeam3D,
    GaussianPulse,
    PhasedGaussianPulse,
    PlaneWaveTFSF3D,
    PointDipole3D,
    RickerSource,
    SmoothCWSource,
    Source3DSpec,
    Waveform,
)

__all__ = [
    "BBox3D",
    "CPMLParams3D",
    "CPMLState3D",
    "CWSource",
    "DFTMonitor3D",
    "EnergyBox3D",
    "FDTD3DSolver",
    "GaussianBeam3D",
    "GaussianPulse",
    "MaterialSpec3D",
    "Monitor3DLike",
    "NPML3DSpec",
    "PhasedGaussianPulse",
    "PlaneWaveTFSF3D",
    "PointDipole3D",
    "RickerSource",
    "SliceRecorder3D",
    "SmoothCWSource",
    "Source3DLike",
    "Source3DSpec",
    "StiffnessADE3D",
    "Waveform",
    "YeeGrid3D",
    "average_face_3d",
    "average_staggered_3d",
    "avg_x_3d_vjp",
    "avg_y_3d_vjp",
    "avg_z_3d_vjp",
    "box_flux_3d",
    "dipole_power_3d",
    "normalize_npml_3d",
    "ohmic_absorption_3d",
    "plane_flux_3d",
]
