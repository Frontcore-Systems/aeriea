"""Dynamic 1-RC Thevenin LiPo battery voltage sag and state-of-charge model in Warp."""
import numpy as np
import torch
import warp as wp

from .params import BATTERY


@wp.func
def lipo_ocv_cell(soc: float) -> float:
    """
    Piecewise-linear LiPo open-circuit voltage per cell (V) as a function of state of charge in [0, 1].

    Captures the flat mid-discharge plateau (3.70-3.95 V/cell in 20-80%) and steep knees at both ends.
    """
    s = wp.clamp(soc, 0.0, 1.0)
    if s >= 0.85:
        return 3.98 + (s - 0.85) * (4.20 - 3.98) / 0.15
    if s >= 0.20:
        return 3.70 + (s - 0.20) * (3.98 - 3.70) / 0.65
    if s >= 0.05:
        return 3.50 + (s - 0.05) * (3.70 - 3.50) / 0.15
    return 3.30 + s * (3.50 - 3.30) / 0.05


@wp.kernel
def step_battery(
    qvel: wp.array2d(dtype=float),
    coefficients: wp.array2d(dtype=float),
    running: wp.array(dtype=wp.int32),
    drones: int,
    nv: int,
    nu: int,
    dofs: wp.vec4i,
    spin: wp.vec4,
    r0_col: int,
    k_power: float,
    cells: float,
    v_nom: float,
    v_min: float,
    inv_cap_as: float,
    r1: float,
    inv_tau_rc: float,
    i_idle: float,
    i_max: float,
    dt: float,
    scale_low: float,
    scale_high: float,
    soc: wp.array(dtype=float),
    v_rc: wp.array(dtype=float),
    v_term: wp.array(dtype=float),
    v_scale: wp.array(dtype=float),
    current: wp.array(dtype=float),
    ctrl: wp.array2d(dtype=float),
):
    """
    Advance the 1-RC Thevenin LiPo battery model by one physics step and scale motor speed commands.

    Equations (Sanchez Roncero et al., KTH; 1-RC Thevenin ECM):
        P_elec = k_power * sum_m(omega_m^3)
        I      = clamp(i_idle + P_elec / max(V_term, v_min), i_idle, i_max)
        dSoC   = -I * dt / (3600 * Q_Ah)
        dV_rc  = (I * R1 - V_rc) * dt / (R1 * C1)
        V_term = max(cells * OCV(SoC) - I * R0 - V_rc, v_min)
        scale  = clamp(V_term / V_nom, scale_low, scale_high)
    """
    i = wp.tid()
    if running[i] == 0:
        return
    world = i / drones
    drone = i - world * drones
    first = drone * nv

    power = float(0.0)
    for m in range(4):
        omega = wp.max(spin[m] * qvel[world, first + dofs[m]], 0.0)
        power += k_power * omega * omega * omega

    v_prev = wp.max(v_term[i], v_min)
    amp = wp.clamp(i_idle + power / v_prev, i_idle, i_max)
    s_next = wp.clamp(soc[i] - amp * dt * inv_cap_as, 0.0, 1.0)
    r0 = wp.max(coefficients[i, r0_col], 1.0e-4)
    # Exact exponential integration for the RC polarization branch (unconditionally stable for any dt)
    decay = wp.exp(-dt * inv_tau_rc)
    v_rc_next = v_rc[i] * decay + (amp * r1) * (1.0 - decay)
    v_oc = cells * lipo_ocv_cell(s_next)
    v_next = wp.max(v_oc - amp * r0 - v_rc_next, v_min)
    scale = wp.clamp(v_next / v_nom, scale_low, scale_high)

    soc[i] = s_next
    v_rc[i] = v_rc_next
    v_term[i] = v_next
    v_scale[i] = scale
    current[i] = amp

    base = drone * nu
    for m in range(4):
        ctrl[world, base + m] = ctrl[world, base + m] * scale


class BatteryModel:
    """Device-side 1-RC Thevenin LiPo battery pack state for batches of quadcopters."""

    def __init__(self, model, data, rotors, layout, rows, running, coefficients, r0_col, timestep, config=None):
        """
        Args:
            model (mujoco.MjModel): Quadrotor model providing rotor_k_torque.
            data (mujoco_warp.Data): Warp simulation data (reads qvel, scales ctrl[0:4]).
            rotors (Rotors): Rotor joint DOFs and spin directions.
            layout (DroneLayout): Drone stride layout per world.
            rows (int): Total drones across all worlds (worlds * drones).
            running (wp.array): Active drone mask (int32).
            coefficients (wp.array2d): Per-drone coefficient table holding battery_r0 at r0_col.
            r0_col (int): Column index of battery_r0 in coefficients.
            timestep (float): Physics step in s.
            config (dict, None): Optional overrides for BATTERY parameters.
        """
        cfg = dict(BATTERY)
        if config is not None:
            cfg.update(config)
        if cfg["cells"] < 1 or cfg["capacity_ah"] <= 0.0 or cfg["esc_efficiency"] <= 0.0:
            raise ValueError(f"invalid battery configuration: {cfg}")
        if cfg["r1"] <= 0.0 or cfg["c1"] <= 0.0:
            raise ValueError(f"battery RC parameters must be positive, got r1={cfg['r1']}, c1={cfg['c1']}")

        device = data.qvel.device
        self.rows = int(rows)
        self.drones = int(layout.drones)
        self.cells = float(cfg["cells"])
        self.v_nom = self.cells * float(cfg["v_nom_cell"])
        self.v_full = self.cells * float(cfg["v_full_cell"])
        self.v_min = self.cells * float(cfg["v_empty_cell"]) * 0.85

        k_torque = float(model.numeric("rotor_k_torque").data[0])
        k_power = k_torque / float(cfg["esc_efficiency"])
        inv_cap_as = 1.0 / (3600.0 * float(cfg["capacity_ah"]))
        inv_tau_rc = 1.0 / (float(cfg["r1"]) * float(cfg["c1"]))

        self.soc_init = wp.full(rows, 1.0, dtype=float, device=device)
        self.soc = wp.full(rows, 1.0, dtype=float, device=device)
        self.v_rc = wp.zeros(rows, dtype=float, device=device)
        self.v_term = wp.full(rows, self.v_full, dtype=float, device=device)
        self.v_scale = wp.full(rows, min(self.v_full / self.v_nom, float(cfg["scale_clamp"][1])),
                               dtype=float, device=device)
        self.current = wp.full(rows, float(cfg["i_idle"]), dtype=float, device=device)

        self._soc_init_t = wp.to_torch(self.soc_init)
        self._soc_t = wp.to_torch(self.soc)
        self._v_rc_t = wp.to_torch(self.v_rc)
        self._v_term_t = wp.to_torch(self.v_term)
        self._v_scale_t = wp.to_torch(self.v_scale)
        self._current_t = wp.to_torch(self.current)
        self._scale_low, self._scale_high = float(cfg["scale_clamp"][0]), float(cfg["scale_clamp"][1])
        self._i_idle = float(cfg["i_idle"])

        dofs = wp.vec4i(*rotors.dofs.tolist())
        spin = wp.vec4(*rotors.spin.tolist())
        self._launch = wp.launch(
            step_battery,
            dim=rows,
            inputs=[
                data.qvel, coefficients, running, layout.drones, layout.nv, layout.nu, dofs, spin, int(r0_col),
                float(k_power), self.cells, self.v_nom, self.v_min, float(inv_cap_as), float(cfg["r1"]),
                float(inv_tau_rc), self._i_idle, float(cfg["i_max"]), float(timestep),
                self._scale_low, self._scale_high,
            ],
            outputs=[self.soc, self.v_rc, self.v_term, self.v_scale, self.current, data.ctrl],
            device=device,
            record_cmd=True,
        )

    def launch(self):
        """Advance battery state and apply voltage scaling to rotor speed commands."""
        self._launch.launch()

    def set_initial_soc(self, values):
        """
        Set initial state-of-charge per drone in [0.05, 1.0] used on reset.

        Args:
            values (torch.Tensor): Tensor of shape (rows,) or (rows, 1) with initial SoC.
        """
        flat = values.reshape(-1).to(device=self._soc_init_t.device, dtype=torch.float32).clamp(0.05, 1.0)
        self._soc_init_t.copy_(flat)

    def restart(self, world_mask):
        """
        Reset battery SoC and polarization voltage for worlds that start anew.

        Args:
            world_mask (torch.Tensor): Boolean mask of shape (worlds,) indicating resetting worlds.
        """
        # Branchless masked update so restart() is safe inside TorchCapture CUDA graph recording
        mask = world_mask.to(device=self._soc_t.device, dtype=torch.bool).repeat_interleave(self.drones)
        soc0 = self._soc_init_t
        # Piecewise-linear OCV matching lipo_ocv_cell
        ocv = torch.where(
            soc0 >= 0.85,
            3.98 + (soc0 - 0.85) * (4.20 - 3.98) / 0.15,
            torch.where(
                soc0 >= 0.20,
                3.70 + (soc0 - 0.20) * (3.98 - 3.70) / 0.65,
                torch.where(
                    soc0 >= 0.05,
                    3.50 + (soc0 - 0.05) * (3.70 - 3.50) / 0.15,
                    3.30 + soc0 * (3.50 - 3.30) / 0.05,
                ),
            ),
        )
        v0 = self.cells * ocv
        scale0 = (v0 / self.v_nom).clamp(self._scale_low, self._scale_high)
        self._soc_t.copy_(torch.where(mask, soc0, self._soc_t))
        self._v_rc_t.copy_(torch.where(mask, torch.zeros_like(self._v_rc_t), self._v_rc_t))
        self._v_term_t.copy_(torch.where(mask, v0, self._v_term_t))
        self._v_scale_t.copy_(torch.where(mask, scale0, self._v_scale_t))
        self._current_t.copy_(torch.where(mask, torch.full_like(self._current_t, self._i_idle), self._current_t))

    def telemetry(self, drone_index=0):
        """
        Read host-side voltage (V), current (A), SoC in [0, 1], and voltage scale for one drone.

        Args:
            drone_index (int): Flat drone index (default 0).
        Returns:
            info (dict): Keys voltage_v, current_a, soc, scale.
        """
        idx = int(drone_index)
        return dict(
            voltage_v=float(self.v_term.numpy()[idx]),
            current_a=float(self.current.numpy()[idx]),
            soc=float(self.soc.numpy()[idx]),
            scale=float(self.v_scale.numpy()[idx]),
            cells=int(self.cells),
        )
