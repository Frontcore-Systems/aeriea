"""Rotor aerodynamics of the quadcopter with one term per flag."""
import math

import mujoco
import numpy as np
import warp as wp

from .battery import BatteryModel
from .ground_rays import GroundRays
from .params import (ADVANCE_RATIO, AIR_DENSITY, BODY_DRAG, GROUND, MOTOR_ASYM, ROOT_BODY, ROTOR_AERO, ROTOR_RADIUS,
                     ROTOR_SITES, VRS, VRS_GRID, VRS_MODEL, WAKE)
from .rotor_wake import RotorWake
from .vrs_inflow import inflow_table

# Columns of the base coefficient table (golden-traced 8 columns)
COEFFICIENTS = (
    ("drag", "rotor_drag_scale", "flap"), ("inflow", "rotor_inflow_scale", "flap"),
    ("flap", "rotor_flap_scale", "flap"), ("thrust_decay", "thrust_decay_scale", "wake"),
    ("wake_turbulence", "wake_turbulence_scale", "wake"), ("vrs_inflow", "vrs_inflow_scale", "vrs"),
    ("vrs_fluctuation", "vrs_fluctuation_scale", "vrs"), ("ground_gain", "ground_gain_scale", "ground"),
)

# Columns of the extended physics coefficient table (kept separate to preserve golden-trace RNG draws)
EXTRA_COEFFICIENTS = (
    ("battery_r0", "battery_r0_scale", "battery"), ("body_drag", "body_drag_scale", "body_drag"),
    ("advance_gain", "advance_gain_scale", "advance"), ("motor_tau_down", "motor_tau_down_scale", "motor_asym"),
)


@wp.func
def lookup(table: wp.array2d(dtype=float), row: float, column: float):
    """
    Read a table between its points.

    Args:
        table (wp.array2d): Values on an even grid.
        row (float): Place along the rows in grid steps.
        column (float): Place along the columns in grid steps.
    Returns:
        value (float): Value interpolated between the four points around the place.
    """
    r = wp.clamp(row, 0.0, float(table.shape[0] - 1) - 1.0e-4)
    c = wp.clamp(column, 0.0, float(table.shape[1] - 1) - 1.0e-4)
    i, j = int(r), int(c)
    u, v = r - float(i), c - float(j)
    return (1.0 - u) * ((1.0 - v) * table[i, j] + v * table[i, j + 1]) \
        + u * ((1.0 - v) * table[i + 1, j] + v * table[i + 1, j + 1])


@wp.kernel
def count_step(tick: wp.array(dtype=wp.int32)):
    """
    Count one physics step.

    Args:
        tick (wp.array): Physics steps since the environment was made.
    """
    tick[0] = tick[0] + 1


@wp.kernel
def rotor_drag_flap(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), wind: wp.array(dtype=wp.vec3),
                    local_wind: wp.array2d(dtype=wp.vec3), coefficients: wp.array2d(dtype=float),
                    hubs: wp.array(dtype=wp.vec3), drones: int, nq: int, nv: int, dofs: wp.vec4i, spin: wp.vec4,
                    wake: int, vrs: int, advance: int, qfrc: wp.array2d(dtype=float)):
    """
    Write the rotor drag and the blade flapping moment of every drone onto its free joint.

    Args:
        qpos (wp.array2d): Joint positions of each world with the drones one after the other.
        qvel (wp.array2d): Joint velocities of each world with the drones one after the other.
        wind (wp.array): Wind of each world in the world frame in m/s.
        local_wind (wp.array2d): Wind added at each rotor of each drone and world in the world frame in m/s.
        coefficients (wp.array2d): Coefficients of each drone and world in the order of COEFFICIENTS.
        hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        drones (int): Drones in each world.
        nq (int): Joint positions of one drone.
        nv (int): Joint velocities of one drone.
        dofs (wp.vec4i): Place of the four rotor speeds among the joint velocities of one drone.
        spin (wp.vec4): Spin direction of each rotor with plus one counter-clockwise from above.
        wake (int): One when the wake term changes the thrust in the wind of other drones.
        vrs (int): One when the vortex ring state term changes the thrust in descent.
        qfrc (wp.array2d): Applied force in N in the world frame and moment in N m in the body frame on each free joint.
    """
    i = wp.tid()
    world = i / drones
    drone = i - world * drones
    first, start = drone * nv, drone * nq
    # MuJoCo keeps the scalar part of the attitude first and Warp keeps it last
    attitude = wp.normalize(wp.quat(qpos[world, start + 4], qpos[world, start + 5], qpos[world, start + 6],
                                    qpos[world, start + 3]))
    velocity = wp.quat_rotate_inv(attitude, wp.vec3(qvel[world, first], qvel[world, first + 1],
                                                    qvel[world, first + 2]))
    rates = wp.vec3(qvel[world, first + 3], qvel[world, first + 4], qvel[world, first + 5])
    up = wp.vec3(0.0, 0.0, 1.0)
    force = wp.vec3(0.0, 0.0, 0.0)
    moment = wp.vec3(0.0, 0.0, 0.0)
    for m in range(4):
        eta = wp.max(spin[m] * qvel[world, first + dofs[m]], 0.0)
        calm = velocity + wp.cross(rates, hubs[m]) - wp.quat_rotate_inv(attitude, wind[world])
        air = calm - wp.quat_rotate_inv(attitude, local_wind[i, m])
        along = air[2]
        if wake == 1:
            along = calm[2]
        if vrs == 1 and along < 0.0:
            along = 0.0
        if advance == 1 and along > 0.0:
            along = 0.0
        drag = -eta * wp.vec3(coefficients[i, 0] * air[0], coefficients[i, 0] * air[1], coefficients[i, 1] * along)
        force += drag
        moment += wp.cross(hubs[m], drag) - coefficients[i, 2] * eta * wp.cross(air, up)
    pushed = wp.quat_rotate(attitude, force)
    for axis in range(3):
        qfrc[world, first + axis] = pushed[axis]
        qfrc[world, first + 3 + axis] = moment[axis]


@wp.kernel
def body_drag_wrench(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    wind: wp.array(dtype=wp.vec3),
    coefficients: wp.array2d(dtype=float),
    drones: int,
    nq: int,
    nv: int,
    rho: float,
    cd_area: wp.vec3,
    cop_offset: wp.vec3,
    overwrite: int,
    qfrc: wp.array2d(dtype=float),
):
    """Apply anisotropic quadratic fuselage drag and CoP pitching moment (NeuroBEM, Bauersfeld et al. RSS 2021)."""
    i = wp.tid()
    world = i / drones
    drone = i - world * drones
    first, start = drone * nv, drone * nq
    attitude = wp.normalize(wp.quat(qpos[world, start + 4], qpos[world, start + 5], qpos[world, start + 6],
                                    qpos[world, start + 3]))
    v_world = wp.vec3(qvel[world, first], qvel[world, first + 1], qvel[world, first + 2]) - wind[world]
    air_b = wp.quat_rotate_inv(attitude, v_world)
    gain = -0.5 * rho * coefficients[i, 1]
    force_b = wp.vec3(
        gain * cd_area[0] * wp.abs(air_b[0]) * air_b[0],
        gain * cd_area[1] * wp.abs(air_b[1]) * air_b[1],
        gain * cd_area[2] * wp.abs(air_b[2]) * air_b[2],
    )
    moment_b = wp.cross(cop_offset, force_b)
    force_w = wp.quat_rotate(attitude, force_b)
    if overwrite == 1:
        for axis in range(3):
            qfrc[world, first + axis] = force_w[axis]
            qfrc[world, first + 3 + axis] = moment_b[axis]
    else:
        for axis in range(3):
            qfrc[world, first + axis] = qfrc[world, first + axis] + force_w[axis]
            qfrc[world, first + 3 + axis] = qfrc[world, first + 3 + axis] + moment_b[axis]


@wp.kernel
def motor_asym_torque(
    qvel: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    gainprm: wp.array3d(dtype=float),
    biasprm: wp.array3d(dtype=float),
    coefficients: wp.array2d(dtype=float),
    running: wp.array(dtype=wp.int32),
    drones: int,
    nv: int,
    nu: int,
    dofs: wp.vec4i,
    spin: wp.vec4,
    tau_nom: float,
    tau_up: float,
    qfrc: wp.array2d(dtype=float),
):
    """Apply extra hinge torque for piecewise asymmetric spin-up/spin-down lag (Faessler et al., RA-L 2017)."""
    i = wp.tid()
    world = i / drones
    drone = i - world * drones
    first = drone * nv
    if running[i] == 0:
        for m in range(4):
            qfrc[world, first + dofs[m]] = 0.0
        return
    g_row = wp.min(world, gainprm.shape[0] - 1)
    b_row = wp.min(world, biasprm.shape[0] - 1)
    tau_down = wp.max(coefficients[i, 3], 1.0e-4)
    alpha_up = tau_nom / tau_up
    alpha_down = tau_nom / tau_down
    base = drone * nu
    for m in range(4):
        omega = wp.max(spin[m] * qvel[world, first + dofs[m]], 0.0)
        omega_cmd = ctrl[world, base + m]
        kp = gainprm[g_row, base + m, 0]
        kv = wp.max(-biasprm[b_row, base + m, 2], 0.0)
        act_force = kp * omega_cmd - kv * omega
        alpha = alpha_up if act_force >= 0.0 else alpha_down
        qfrc[world, first + dofs[m]] = spin[m] * (alpha - 1.0) * act_force


@wp.kernel
def rotor_thrust(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), wind: wp.array(dtype=wp.vec3),
                 local_wind: wp.array2d(dtype=wp.vec3), coefficients: wp.array2d(dtype=float),
                 extra_coefficients: wp.array2d(dtype=float), running: wp.array(dtype=wp.int32),
                 tick: wp.array(dtype=wp.int32), hubs: wp.array(dtype=wp.vec3),
                 baseline: wp.array2d(dtype=float), added: wp.array2d(dtype=float),
                 distance: wp.array2d(dtype=float), drones: int, nq: int, nv: int, nu: int, dofs: wp.vec4i,
                 spin: wp.vec4, k_thrust: float, hover_gain: float, radius: float, dt: float, wake: int, vrs: int,
                 ground: int, use_advance: int, wake_low: float, wake_high: float, grid: wp.vec4, inflow_gain: float,
                 kappa: float, peak: float, vrs_low: float, vrs_high: float, noise_rate: float, coefficient: float,
                 reach: float, fade: float, lowest: float, cap: float, adv_k_mu: float, adv_k_axial: float,
                 adv_k_axial_sq: float, adv_low: float, adv_high: float, noise: wp.array2d(dtype=float),
                 ctrl: wp.array2d(dtype=float)):
    """
    Write the thrust of every running rotor with the wake and descent and ground factors.

    Args:
        qpos (wp.array2d): Joint positions of each world with the drones one after the other.
        qvel (wp.array2d): Joint velocities of each world with the drones one after the other.
        wind (wp.array): Wind of each world in the world frame in m/s.
        local_wind (wp.array2d): Wind of the other wakes at each rotor in the world frame in m/s.
        coefficients (wp.array2d): Coefficients of each drone and world in the order of COEFFICIENTS.
        running (wp.array): One for each drone and world that runs.
        tick (wp.array): Physics steps since the environment was made.
        hubs (wp.array): Place of the four rotor hubs in the body frame in m.
        baseline (wp.array2d): Baseline induced velocity over v_h by in-plane and axial speed.
        added (wp.array2d): Inflow the vortex ring state adds over v_h by in-plane and axial speed.
        distance (wp.array2d): Distance from each rotor to the ground along its axis in m.
        drones (int): Drones in each world.
        nq (int): Joint positions of one drone.
        nv (int): Joint velocities of one drone.
        nu (int): Controls of one drone.
        dofs (wp.vec4i): Place of the four rotor speeds among the joint velocities of one drone.
        spin (wp.vec4): Spin direction of each rotor.
        k_thrust (float): Thrust in N per rad²/s².
        hover_gain (float): Hover induced velocity per rotor speed in m/rad.
        radius (float): Rotor radius in m.
        dt (float): Physics step in s.
        wake (int): One when the wake term is on.
        vrs (int): One when the vortex ring state term is on.
        ground (int): One when the ground effect term is on.
        wake_low (float): Lowest thrust factor of the wake term.
        wake_high (float): Highest thrust factor of the wake term.
        grid (wp.vec4): Lowest speed and grid steps per unit speed of both table axes.
        inflow_gain (float): Slope s of the thrust per unit of k_z.
        kappa (float): Inflow factor of Johnson.
        peak (float): Largest inflow the vortex ring state adds over v_h.
        vrs_low (float): Lowest thrust factor of the vortex ring state term.
        vrs_high (float): Highest thrust factor of the vortex ring state term.
        noise_rate (float): Rate of the thrust noise in units of v_h over the rotor radius.
        coefficient (float): Thrust coefficient C_T of the ground effect source.
        reach (float): Height in rotor radii beyond which the ground adds nothing.
        fade (float): Rotor radii below the reach over which the gain fades out.
        lowest (float): Lowest height in rotor radii the ratio is worked out for.
        cap (float): Highest thrust ratio of the ground effect.
        noise (wp.array2d): Thrust noise of each rotor with a spread of one.
        ctrl (wp.array2d): Four speed commands in rad/s and four thrusts in N for each drone.
    """
    i = wp.tid()
    if running[i] == 0:
        return
    world = i / drones
    drone = i - world * drones
    first, start = drone * nv, drone * nq
    attitude = wp.normalize(wp.quat(qpos[world, start + 4], qpos[world, start + 5], qpos[world, start + 6],
                                    qpos[world, start + 3]))
    velocity = wp.quat_rotate_inv(attitude, wp.vec3(qvel[world, first], qvel[world, first + 1],
                                                    qvel[world, first + 2]))
    rates = wp.vec3(qvel[world, first + 3], qvel[world, first + 4], qvel[world, first + 5])
    blows = wp.quat_rotate_inv(attitude, wind[world])
    for m in range(4):
        omega = wp.max(spin[m] * qvel[world, first + dofs[m]], 0.0)
        factor = float(1.0)
        # A rotor that barely turns has no hover induced velocity to measure the flow with
        if omega > 1.0:
            hover = hover_gain * omega
            air = velocity + wp.cross(rates, hubs[m]) - blows
            across = wp.sqrt(air[0] * air[0] + air[1] * air[1])
            random = wp.rand_init(tick[0], i * 4 + m)
            if wake == 1:
                felt = wp.quat_rotate_inv(attitude, local_wind[i, m])
                changed = 1.0 - coefficients[i, 3] * (-felt[2]) / k_thrust
                changed += coefficients[i, 4] * wp.min(wp.length(felt) / hover, 1.0) * wp.randn(random)
                factor *= wp.clamp(changed, wake_low, wake_high)
            if vrs == 1:
                # The noise runs in every state so it is ready when the rotor enters the vortex ring
                keep = wp.max(1.0 - noise_rate * hover / radius * dt, 0.0)
                noise[i, m] = keep * noise[i, m] + wp.sqrt(1.0 - keep * keep) * wp.randn(random)
                if air[2] < 0.0:
                    row = (across / hover - grid[0]) * grid[1]
                    column = (air[2] / hover - grid[2]) * grid[3]
                    more = coefficients[i, 5] * lookup(added, row, column)
                    through = air[2] / hover + kappa * (lookup(baseline, row, column) + more)
                    level = kappa * lookup(baseline, row, -grid[2] * grid[3])
                    changed = 1.0 - coefficients[i, 1] * inflow_gain * (through - level)
                    changed += coefficients[i, 6] * more / peak * noise[i, m]
                    factor *= wp.clamp(changed, vrs_low, vrs_high)
            if ground == 1:
                height = distance[world, drone * 4 + m] / radius
                if height >= 0.0 and height < reach:
                    advance = across / (omega * radius)
                    lean = 2.0 / coefficient * (wp.sqrt(advance * advance * advance * advance
                                                        + 0.25 * coefficient * coefficient) - advance * advance)
                    image = lean / (4.0 * wp.max(height, lowest))
                    ratio = 1.0 / wp.max(1.0 - image * image, 1.0 / cap)
                    near = wp.min((reach - height) / fade, 1.0)
                    factor *= 1.0 + coefficients[i, 7] * (ratio - 1.0) * near
            if use_advance == 1:
                tip = omega * radius
                mu = across / tip
                lam = wp.max(air[2], 0.0) / tip
                delta = adv_k_mu * mu * mu - adv_k_axial * lam - adv_k_axial_sq * lam * lam
                factor *= wp.clamp(1.0 + extra_coefficients[i, 2] * delta, adv_low, adv_high)
        ctrl[world, drone * nu + 4 + m] = k_thrust * omega * omega * factor


class RotorAero:
    """Runs the terms of the rotor aerodynamics that are on as kernels before each physics step."""

    def __init__(self, model, model_wp, data, rotors, layout, rows, running, timestep, flap=False, wake=False,
                 vrs=False, ground=False, battery=False, body_drag=False, advance=False, motor_asym=False):
        """
        Args:
            model (mujoco.MjModel): Model whose first drone gives the places of the rotor hubs.
            model_wp (mujoco_warp.Model): Model of the simulation.
            data (mujoco_warp.Data): Data of the simulation.
            rotors (Rotors): Rotor constants and joint places and spin directions.
            layout (DroneLayout): Where each drone lies in the state and the controls.
            rows (int): Number of drones in all worlds together.
            running (wp.array): One for each drone and world that runs.
            timestep (float): Physics step in s.
            flap (bool): Whether the rotor drag and the blade flapping of RotorPy are on.
            wake (bool): Whether the rotors feel the wakes of the other drones of their world.
            vrs (bool): Whether the vortex ring state model changes the thrust in descent.
            ground (bool): Whether the ground effect changes the thrust near the floor.
            battery (bool): Whether the 1-RC Thevenin LiPo battery sag model is on.
            body_drag (bool): Whether anisotropic quadratic fuselage drag and CoP moment are on.
            advance (bool): Whether oblique-inflow advance-ratio thrust loss is on.
            motor_asym (bool): Whether asymmetric spin-up/spin-down motor lag is on.
        """
        device = data.qvel.device
        self.flags = dict(
            flap=bool(flap), wake=bool(wake), vrs=bool(vrs), ground=bool(ground),
            battery=bool(battery), body_drag=bool(body_drag), advance=bool(advance), motor_asym=bool(motor_asym),
        )
        # Nominal coefficients that the randomizer factors multiply
        self.nominal = tuple(ROTOR_AERO[name] for name, _, _ in COEFFICIENTS)
        self.coefficients = wp.array(np.tile(np.asarray(self.nominal, dtype=np.float32), (rows, 1)), dtype=float,
                                     device=device)
        self._table = wp.to_torch(self.coefficients)
        self.extra_nominal = tuple(ROTOR_AERO[name] for name, _, _ in EXTRA_COEFFICIENTS)
        self.extra_coefficients = wp.array(np.tile(np.asarray(self.extra_nominal, dtype=np.float32), (rows, 1)),
                                           dtype=float, device=device)
        self._extra_table = wp.to_torch(self.extra_coefficients)
        # Wind the wakes of other drones add at each rotor in m/s
        self.local_wind = wp.zeros((rows, 4), dtype=wp.vec3, device=device)
        self.hubs = wp.array(self.hub_places(model), dtype=wp.vec3, device=device)
        # Physics steps since the start that time the wake and seed the noise
        self.tick = wp.zeros(1, dtype=wp.int32, device=device)
        area = math.pi * ROTOR_RADIUS**2
        hover_gain = math.sqrt(rotors.k_thrust / (2.0 * AIR_DENSITY * area))
        dofs, spin = wp.vec4i(*rotors.dofs.tolist()), wp.vec4(*rotors.spin.tolist())
        # A wake needs another drone in the world to be felt
        self.wake = None
        if wake and layout.drones > 1:
            self.wake = RotorWake(model_wp, data, rotors, layout, rows, running, self.tick, self.hubs,
                                  self.local_wind, hover_gain, timestep)
        self.rays = GroundRays(model_wp, data, layout, rows, self.hubs) if ground else None
        self.battery = (
            BatteryModel(model, data, rotors, layout, rows, running, self.extra_coefficients, 0, timestep)
            if battery else None
        )
        self._launches = []
        if wake or vrs or ground or advance:
            base, more = inflow_table() if vrs else (np.zeros((2, 2), np.float32), np.zeros((2, 2), np.float32))
            (x_low, x_high, x_count), (z_low, z_high, z_count) = VRS_GRID["in_plane"], VRS_GRID["axial"]
            grid = wp.vec4(x_low, (x_count - 1) / (x_high - x_low), z_low, (z_count - 1) / (z_high - z_low))
            # Inflow the model adds at point X in axial flow
            peak = VRS_MODEL["inflow_x"] - (VRS_MODEL["z_x"] + 2.0)
            self.baseline = wp.array(base, dtype=float, device=device)
            self.added = wp.array(more, dtype=float, device=device)
            self.noise = wp.zeros((rows, 4), dtype=float, device=device)
            distance = self.rays.distance if ground else wp.full((1, 4), -1.0, dtype=float, device=device)
            self._launches.append(wp.launch(
                rotor_thrust, dim=rows,
                inputs=[data.qpos, data.qvel, model_wp.opt.wind, self.local_wind, self.coefficients,
                        self.extra_coefficients, running, self.tick, self.hubs, self.baseline, self.added,
                        distance, layout.drones, layout.nq, layout.nv, layout.nu, dofs, spin, rotors.k_thrust,
                        hover_gain, ROTOR_RADIUS, float(timestep), int(self.wake is not None), int(vrs), int(ground),
                        int(advance), *WAKE["thrust_clamp"], grid,
                        2.0 / math.sqrt(2.0 * AIR_DENSITY * area * rotors.k_thrust), VRS["kappa"], peak,
                        *VRS["thrust_clamp"], VRS["noise_rate"],
                        2.0 * rotors.k_thrust / (AIR_DENSITY * math.pi * ROTOR_RADIUS**4), GROUND["reach"],
                        GROUND["fade"], GROUND["lowest"], GROUND["cap"], ADVANCE_RATIO["k_mu"],
                        ADVANCE_RATIO["k_axial"], ADVANCE_RATIO["k_axial_sq"], *ADVANCE_RATIO["thrust_clamp"]],
                outputs=[self.noise, data.ctrl], device=device, record_cmd=True,
            ))
        if flap:
            self._launches.append(wp.launch(
                rotor_drag_flap, dim=rows,
                inputs=[data.qpos, data.qvel, model_wp.opt.wind, self.local_wind, self.coefficients, self.hubs,
                        layout.drones, layout.nq, layout.nv, dofs, spin, int(self.wake is not None), int(vrs),
                        int(advance)],
                outputs=[data.qfrc_applied], device=device, record_cmd=True,
            ))
        if body_drag:
            self._launches.append(wp.launch(
                body_drag_wrench, dim=rows,
                inputs=[data.qpos, data.qvel, model_wp.opt.wind, self.extra_coefficients, layout.drones, layout.nq,
                        layout.nv, AIR_DENSITY, wp.vec3(*BODY_DRAG["cd_area"]), wp.vec3(*BODY_DRAG["cop_offset"]),
                        int(not flap)],
                outputs=[data.qfrc_applied], device=device, record_cmd=True,
            ))
        if motor_asym:
            tau_nom = float(model.numeric("rotor_tau").data[0])
            tau_up = float(MOTOR_ASYM["tau_up"])
            if tau_nom <= 0.0 or tau_up <= 0.0:
                raise ValueError(f"motor time constants must be positive, got tau_nom={tau_nom}, tau_up={tau_up}")
            # Zero-copy 3D float views of batched or broadcast actuator gain/bias parameters
            self._gainprm_t = wp.to_torch(model_wp.actuator_gainprm)
            self._biasprm_t = wp.to_torch(model_wp.actuator_biasprm)
            self._gainprm_wp = wp.from_torch(self._gainprm_t)
            self._biasprm_wp = wp.from_torch(self._biasprm_t)
            self._launches.append(wp.launch(
                motor_asym_torque, dim=rows,
                inputs=[data.qvel, data.ctrl, self._gainprm_wp, self._biasprm_wp, self.extra_coefficients, running,
                        layout.drones, layout.nv, layout.nu, dofs, spin, tau_nom, tau_up],
                outputs=[data.qfrc_applied], device=device, record_cmd=True,
            ))
        self._launches.append(wp.launch(count_step, dim=1, inputs=[self.tick], device=device, record_cmd=True))

    @property
    def scales(self):
        """
        Name the factors of the randomizer the terms that are on use.

        Returns:
            names (list): Names of the factors drawn for every drone every episode.
        """
        return [scale for _, scale, flag in COEFFICIENTS + EXTRA_COEFFICIENTS if self.flags[flag]]

    @staticmethod
    def hub_places(model):
        """
        Find the rotor hubs of the first drone and check that every rotor axis is the body z axis.

        Args:
            model (mujoco.MjModel): Model of the quadcopter.
        Returns:
            hubs (np.ndarray): Place of each rotor hub in the body frame in m.
        """
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        root = model.body(ROOT_BODY).id
        frame = data.xmat[root].reshape(3, 3)
        hubs = []
        for name in ROTOR_SITES:
            site = model.site(name).id
            axis = frame.T @ data.site_xmat[site].reshape(3, 3)[:, 2]
            if not np.allclose(axis, (0.0, 0.0, 1.0), atol=1e-6):
                raise ValueError(f"the rotor drag of RotorPy needs the axis of {name} along the body z axis")
            hubs.append(frame.T @ (data.site_xpos[site] - data.xpos[root]))
        return np.asarray(hubs, dtype=np.float32)

    def set_scales(self, values):
        """
        Write the randomizer factors into the coefficients in place.

        Args:
            values (dict): Randomizer factors by name with one row per drone and world.
        """
        for column, (_, scale, flag) in enumerate(COEFFICIENTS):
            if self.flags[flag]:
                self._table[:, column].copy_(self.nominal[column] * values[scale][:, 0])
        for column, (_, scale, flag) in enumerate(EXTRA_COEFFICIENTS):
            if self.flags[flag]:
                self._extra_table[:, column].copy_(self.extra_nominal[column] * values[scale][:, 0])

    def restart(self, world_mask):
        """
        Forget what the worlds that start anew left in the air and reset their battery state.

        Args:
            world_mask (torch.Tensor): Whether each world starts anew.
        """
        if self.wake is not None:
            self.wake.restart(world_mask)
        if self.battery is not None:
            self.battery.restart(world_mask)

    def launch(self):
        """Launch the kernels of one physics step."""
        if self.wake is not None:
            self.wake.launch()
        if self.rays is not None:
            self.rays.launch()
        if self.battery is not None:
            # Run battery before motor_asym so asymmetric lag tracks the voltage-sagged speed command
            self.battery.launch()
        for launch in self._launches:
            launch.launch()
