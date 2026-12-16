"""Constants of the quadcopter physics."""

# Name of the body the whole vehicle hangs on.
ROOT_BODY = "quadcopter"

# Rotor spin joints in Betaflight order
ROTOR_JOINTS = ("propeller_1_spin", "propeller_2_spin", "propeller_3_spin", "propeller_4_spin")

# Actuators in model order with four speed servos and then four thrusts
ACTUATORS = (
    "motor_1", "motor_2", "motor_3", "motor_4",
    "thrust_1", "thrust_2", "thrust_3", "thrust_4",
)

# What each flag of the rotor aerodynamics turns on (golden-traced base set)
AERO_FLAGS = dict(
    aero_flap="the rotor drag and the blade flapping of RotorPy on every rotor",
    aero_wake="the wake of every rotor as particles, which the rotors of the other drones of its world feel",
    aero_vrs="the vortex ring state model of Johnson, which changes the thrust of a rotor in descent",
    aero_ground="the ground effect of Cheeseman and Bennett with the forward flight form of Leishman",
)

# Extended high-fidelity propulsion and aerodynamic flags (opt-in, literature-backed)
EXTRA_AERO_FLAGS = dict(
    aero_battery="dynamic 1-RC Thevenin LiPo voltage sag and SoC discharge (4S 1550 mAh default)",
    aero_body_drag="anisotropic quadratic fuselage drag and center-of-pressure pitching moment (NeuroBEM)",
    aero_advance="high-speed oblique-inflow advance-ratio thrust loss (Gill and D'Andrea)",
    aero_motor_asym="asymmetric BLDC motor spin-up and spin-down lag (Faessler et al.)",
)

ALL_AERO_FLAGS = {**AERO_FLAGS, **EXTRA_AERO_FLAGS}

# Air density in kg/m³
AIR_DENSITY = 1.225

# Rotor radius in m
ROTOR_RADIUS = 0.0635

# Sites of the rotor hubs in Betaflight order
ROTOR_SITES = ("rotor_1", "rotor_2", "rotor_3", "rotor_4")

# Coefficients of the rotor aerodynamics with their sources in docs/physics.md
ROTOR_AERO = dict(
    # Drag in the rotor plane k_d in N s²/rad/m
    drag=5.26e-5,
    # Thrust lost with flow along the rotor axis k_z in N s²/rad/m
    inflow=1.03e-4,
    # Blade flapping moment k_flap in N s²/rad
    flap=0.0,
    # Thrust lost with flow from above b_v in N s³/m/rad²
    thrust_decay=7.5e-8,
    # Spread of the thrust noise in a wake as fast as the hover induced velocity
    wake_turbulence=0.0,
    # Factor f of Johnson on the inflow the vortex ring state adds
    vrs_inflow=1.0,
    # Spread of the thrust noise as a share of thrust where the vortex ring state adds the most inflow
    vrs_fluctuation=0.1,
    # Factor on the thrust the ground adds
    ground_gain=1.0,
    # Ohmic internal resistance R0 of the LiPo pack in ohms (4S 1550 mAh default)
    battery_r0=0.018,
    # Multiplier on fuselage quadratic drag and center-of-pressure torque
    body_drag=1.0,
    # Multiplier on oblique-inflow advance-ratio thrust change
    advance_gain=1.0,
    # Spin-down time constant tau_down in s for asymmetric motor lag
    motor_tau_down=0.045,
)

# 1-RC Thevenin LiPo battery model for 4S 1550 mAh pack (Sanchez Roncero et al., KTH)
BATTERY = dict(
    cells=4,
    capacity_ah=1.55,
    v_nom_cell=3.8,
    v_full_cell=4.2,
    v_empty_cell=3.3,
    r0=0.018,
    r1=0.012,
    c1=75.0,
    i_idle=1.5,
    i_max=120.0,
    esc_efficiency=0.72,
    scale_clamp=(0.65, 1.12),
)

# Anisotropic quadratic fuselage drag Cd*A (m^2) and CoP offset above CoM (m) (Bauersfeld et al., RSS 2021)
BODY_DRAG = dict(
    cd_area=(0.018, 0.022, 0.045),
    cop_offset=(0.0, 0.0, 0.018),
)

# Oblique-inflow advance-ratio thrust model parameters (Gill and D'Andrea, CCTA 2017 / Drones 2019)
ADVANCE_RATIO = dict(
    k_mu=0.60,
    k_axial=1.15,
    k_axial_sq=1.80,
    thrust_clamp=(0.55, 1.08),
)

# Asymmetric BLDC motor spin-up and spin-down time constants in s (Faessler et al., RA-L 2017)
MOTOR_ASYM = dict(
    tau_up=0.020,
    tau_down=0.045,
)

# Wake of a rotor as particles with its sources in docs/physics.md
WAKE = dict(period=0.01, per_emission=4, lifetime=0.3, spread=0.0667, origin=6.0585, length=0.08, merge=6.5,
            cut=6.0, thrust_clamp=(0.3, 1.2))

# Thrust factor bounds and noise rate and inflow factor of the vortex ring state
VRS = dict(thrust_clamp=(0.3, 1.5), noise_rate=1.0, kappa=1.0)

# Reach and fade and lowest height in rotor radii and the thrust ratio cap of the ground effect
GROUND = dict(reach=4.0, fade=1.0, lowest=0.25, cap=2.0)

# Points of table 4 of Johnson with every speed over the hover induced velocity
VRS_MODEL = dict(z_a=-1.5, z_b=-2.1, x_c=0.75, z_d=-0.2, z_n=-0.45, inflow_n=0.85, z_x=-1.5, inflow_x=1.25, z_e=-2.0,
                 x_m=0.95)

# Lowest value and highest value and number of points of each axis of the inflow table
VRS_GRID = dict(in_plane=(0.0, 6.0, 241), axial=(-4.0, 0.0, 401))

# Speed servos of the four rotors and their thrust actuators
MOTOR_ACTUATORS = ACTUATORS[:4]
THRUST_ACTUATORS = ACTUATORS[4:]

# Folders next to this repo that may hold the scene file
MODEL_REPOS = ("inference-suite", "inference_suite", "quadcopter_sim")
