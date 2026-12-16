"""Quantitative unit tests for the 4 extended Aeriea physics models (battery, body drag, advance ratio, motor asym)."""
import numpy as np
import pytest
import torch

from aeriea.model import find_model
from aeriea.params import ADVANCE_RATIO, AIR_DENSITY, BATTERY, BODY_DRAG, MOTOR_ASYM, ROTOR_RADIUS
from aeriea.plant_stepper import PlantStepper


MODEL = str(find_model())


def test_battery_sag_recovery_and_reset():
    """4S 1550 mAh Thevenin battery sags on punch-out, recovers on throttle chop, and resets cleanly."""
    stepper = PlantStepper(MODEL, worlds=1, device="cpu", timestep=0.001, battery=True)
    base = PlantStepper(MODEL, worlds=1, device="cpu", timestep=0.001)
    assert stepper.battery is not None
    assert stepper.battery.cells == 4.0
    assert stepper.battery.telemetry()["voltage_v"] == pytest.approx(4 * BATTERY["v_full_cell"], abs=1e-4)

    # Hover baseline for 150 ms
    hover_cmd = np.full((1, 4), 0.35, dtype=np.float32)
    for _ in range(150):
        stepper.step(hover_cmd)
        base.step(hover_cmd)
    v_hover = stepper.battery.telemetry()
    assert 15.8 < v_hover["voltage_v"] < 16.8
    assert v_hover["current_a"] < 25.0

    # Full-throttle punch-out for 600 ms -> noticeable ohmic + RC voltage sag
    punch_cmd = np.full((1, 4), 1.0, dtype=np.float32)
    for _ in range(600):
        stepper.step(punch_cmd)
        base.step(punch_cmd)
    v_punch = stepper.battery.telemetry()
    assert v_hover["voltage_v"] - v_punch["voltage_v"] > 1.5
    assert v_punch["current_a"] > 60.0
    assert v_punch["soc"] < v_hover["soc"]
    assert v_punch["scale"] < 1.0

    # Sagged pack produces strictly lower rotor speed than unsagged baseline at full throttle
    dofs = stepper.rotors.dofs.numpy()
    spin = stepper.rotors.spin.numpy()
    omega_bat = float(np.mean(spin * stepper.data.qvel.numpy()[0, dofs]))
    omega_base = float(np.mean(spin * base.data.qvel.numpy()[0, dofs]))
    assert omega_bat < omega_base * 0.97

    # Chop throttle back to hover for 1.5 s -> voltage recovers
    for _ in range(1500):
        stepper.step(hover_cmd)
    v_recover = stepper.battery.telemetry()
    assert v_recover["voltage_v"] - v_punch["voltage_v"] > 1.0

    # Episode reset restores full 100% charge and zero polarization voltage
    stepper.aero.restart(torch.tensor([True]))
    v_reset = stepper.battery.telemetry()
    assert v_reset["soc"] == pytest.approx(1.0, abs=1e-6)
    assert v_reset["voltage_v"] == pytest.approx(4 * BATTERY["v_full_cell"], abs=1e-4)


def test_body_drag_quadratic_and_cop_pitch_moment():
    """Body drag scales quadratically with airspeed, applies nose-up CoP torque, and composes cleanly with flap."""
    stepper = PlantStepper(MODEL, worlds=1, device="cpu", timestep=0.001, body_drag=True)
    motors = np.full((1, 4), 0.35, dtype=np.float32)

    def eval_wrench(vx):
        state = stepper.state()
        state["qpos"][0, :7] = [0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0]
        state["qvel"][0, :] = 0.0
        state["qvel"][0, 0] = vx
        stepper.set_state(state)
        stepper.controls(motors)
        return stepper.data.qfrc_applied.numpy()[0, :6].copy()

    w10 = eval_wrench(10.0)
    w20 = eval_wrench(20.0)
    expected_fx_10 = -0.5 * AIR_DENSITY * BODY_DRAG["cd_area"][0] * 100.0
    expected_my_10 = BODY_DRAG["cop_offset"][2] * expected_fx_10
    assert w10[0] == pytest.approx(expected_fx_10, rel=1e-4)
    assert w20[0] == pytest.approx(4.0 * expected_fx_10, rel=1e-4)
    # In FLU (+x forward, +y left, +z up), negative tau_y pitches the nose UP
    assert w10[4] < 0.0
    assert w10[4] == pytest.approx(expected_my_10, rel=1e-4)

    # Repeated controls() calls must overwrite, never accumulate stale wrench
    stepper.controls(motors)
    w20_repeat = stepper.data.qfrc_applied.numpy()[0, :6].copy()
    assert np.allclose(w20_repeat, w20, atol=1e-6)

    # Combining flap + body_drag must equal the sum of their individual wrenches
    only_flap = PlantStepper(MODEL, worlds=1, device="cpu", timestep=0.001, flap=True)
    both = PlantStepper(MODEL, worlds=1, device="cpu", timestep=0.001, flap=True, body_drag=True)
    for env in (only_flap, both):
        st = env.state()
        st["qpos"][0, :7] = [0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0]
        st["qvel"][0, :] = 0.0
        st["qvel"][0, 0] = 15.0
        st["qvel"][0, env.rotors.dofs.numpy()] = env.rotors.spin.numpy() * 1200.0
        env.set_state(st)
        env.controls(motors)
    w_body15 = eval_wrench(15.0)
    w_flap15 = only_flap.data.qfrc_applied.numpy()[0, :6].copy()
    w_both15 = both.data.qfrc_applied.numpy()[0, :6].copy()
    assert np.allclose(w_both15, w_flap15 + w_body15, rtol=1e-4, atol=1e-5)


def test_advance_ratio_thrust_drop_and_no_double_counting():
    """Hover thrust is exact; fast oblique inflow drops thrust monotonically; flap skips duplicate climb drag."""
    stepper = PlantStepper(MODEL, worlds=1, device="cpu", timestep=0.001, advance=True)
    motors = np.full((1, 4), 0.7, dtype=np.float32)
    omega = 2000.0
    t_static = stepper.rotors.k_thrust * omega * omega

    def thrust_at(vx, vz):
        st = stepper.state()
        st["qpos"][0, :7] = [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]
        st["qvel"][0, :] = 0.0
        st["qvel"][0, 0] = vx
        st["qvel"][0, 2] = vz
        st["qvel"][0, stepper.rotors.dofs.numpy()] = stepper.rotors.spin.numpy() * omega
        stepper.set_state(st)
        stepper.controls(motors)
        return float(stepper.data.ctrl.numpy()[0, 4])

    # Static hover: exact k_thrust * omega^2
    assert thrust_at(0.0, 0.0) == pytest.approx(t_static, rel=1e-5)

    # Pure moderate edgewise flow: mild translational lift
    t_edge = thrust_at(10.0, 0.0)
    assert t_edge > t_static

    # High-speed pitched flight (16 m/s in-plane, 19 m/s axial into disk): ~15-25% thrust drop
    t_fast = thrust_at(16.0, 19.0)
    ratio = t_fast / t_static
    assert 0.70 < ratio < 0.88
    assert thrust_at(16.0, 25.0) < t_fast

    # Exact closed-form check
    tip = omega * ROTOR_RADIUS
    mu, lam = 16.0 / tip, 19.0 / tip
    expected_ratio = (
        1.0 + ADVANCE_RATIO["k_mu"] * mu**2
        - ADVANCE_RATIO["k_axial"] * lam - ADVANCE_RATIO["k_axial_sq"] * lam**2
    )
    assert ratio == pytest.approx(expected_ratio, rel=1e-4)

    # With both flap=True and advance=True, rotor_drag_flap must not apply duplicate linear climb drag in z
    both = PlantStepper(MODEL, worlds=1, device="cpu", timestep=0.001, flap=True, advance=True)
    st = both.state()
    st["qpos"][0, :7] = [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]
    st["qvel"][0, :] = 0.0
    st["qvel"][0, 2] = 10.0
    st["qvel"][0, both.rotors.dofs.numpy()] = both.rotors.spin.numpy() * omega
    both.set_state(st)
    both.controls(motors)
    assert both.data.qfrc_applied.numpy()[0, 2] == pytest.approx(0.0, abs=1e-6)


def test_asymmetric_motor_spin_up_vs_spin_down_lag():
    """Spin-up reaches 63.2% near tau_up (20 ms) while spin-down takes near tau_down (45 ms)."""
    asym = PlantStepper(MODEL, worlds=1, device="cpu", timestep=0.001, motor_asym=True)
    dofs = asym.rotors.dofs.numpy()
    spin = asym.rotors.spin.numpy()
    omega_max = asym.rotors.omega_max

    def measure_tau(start_frac, end_frac, steps=120):
        st = asym.state()
        st["qpos"][0, :7] = [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]
        st["qvel"][0, :] = 0.0
        w0 = start_frac * omega_max
        w1 = end_frac * omega_max
        st["qvel"][0, dofs] = spin * w0
        asym.set_state(st)
        cmd = np.full((1, 4), end_frac, dtype=np.float32)
        target = w0 + (1.0 - np.exp(-1.0)) * (w1 - w0)
        for k in range(1, steps + 1):
            asym.step(cmd)
            w = float(np.mean(spin * asym.data.qvel.numpy()[0, dofs]))
            if (w1 > w0 and w >= target) or (w1 < w0 and w <= target):
                return k * 0.001
        return float("inf")

    tau_up = measure_tau(0.2, 0.85)
    tau_down = measure_tau(0.85, 0.2)
    assert abs(tau_up - MOTOR_ASYM["tau_up"]) < 0.004, f"tau_up={tau_up}"
    assert abs(tau_down - MOTOR_ASYM["tau_down"]) < 0.005, f"tau_down={tau_down}"
    assert tau_down > 1.8 * tau_up


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for graph capture test")
def test_cuda_graph_matches_eager_with_all_extended_flags():
    """All 8 physics flags run cleanly under CUDA graph capture and match eager execution."""
    flags = dict(
        flap=True, wake=True, vrs=True, ground=True,
        battery=True, body_drag=True, advance=True, motor_asym=True,
    )
    eager = PlantStepper(MODEL, worlds=2, drones=2, device="cuda:0", timestep=0.001, graph=False, **flags)
    graphed = PlantStepper(MODEL, worlds=2, drones=2, device="cuda:0", timestep=0.001, graph=True, **flags)
    motors = np.full((4, 4), 0.55, dtype=np.float32)
    for _ in range(100):
        eager.step(motors)
        graphed.step(motors)
    assert np.allclose(eager.data.qpos.numpy(), graphed.data.qpos.numpy(), atol=1e-4)
    assert np.allclose(eager.battery.v_term.numpy(), graphed.battery.v_term.numpy(), atol=1e-4)
    assert np.allclose(eager.battery.soc.numpy(), graphed.battery.soc.numpy(), atol=1e-5)
