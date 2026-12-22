"""Vehicle data: known to both the simulator and the autopilot."""
from dataclasses import dataclass

G0 = 9.80665  # standard gravity, used only to define Isp [m/s^2]


@dataclass(frozen=True)
class Vehicle:
    mass0: float = 10_000.0          # initial mass [kg]
    fuel0: float = 4_000.0           # initial fuel [kg]
    max_thrust: float = 250_000.0    # [N]
    isp: float = 320.0               # specific impulse [s]
    CdA: float = 30.0                # drag coefficient times area [m^2]
    max_tilt_deg: float = 30.0       # max thrust angle from vertical [deg]

    @property
    def dry_mass(self):
        return self.mass0 - self.fuel0