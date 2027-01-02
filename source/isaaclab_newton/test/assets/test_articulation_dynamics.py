# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless real-Newton coverage of the joint-space dynamics an articulation reads from its solver.

With :attr:`~isaaclab.assets.ArticulationCfg.enable_dynamics`, the solver publishes the joint-space mass matrix
``M(q)`` and the generalized bias ``b = C(q, q_dot) q_dot + g(q)`` of the state that each step or forward leaves
behind, and :attr:`mass_matrix` and :attr:`generalized_bias_forces` gather them without evaluating anything. Without
it, both accessors evaluate Newton's ``eval_*`` functions. Either way they must equal ``eval_mass_matrix`` and
``gravity_force + coriolis_force`` of ``eval_inverse_dynamics_passive`` on the live joint state, gathered to the
articulation's public DoF order.

:attr:`coriolis_matrix` always evaluates Newton's ``eval_coriolis_matrix``, in the layout of :attr:`mass_matrix`, so
``coriolis_matrix @ v + gravity_compensation_forces`` must equal :attr:`generalized_bias_forces`, with ``v`` the
generalized velocity: the root's center-of-mass twist for a floating base, then :attr:`joint_vel`. Backends other than
Newton raise ``NotImplementedError``.

Each scene holds two articulations per environment, sharing one solver world: the fixed spatial chain (prismatic and
revolute joints, center-of-mass offsets, armature and implicit drives) and the floating two-leg robot, whose public
joint order permutes its backend joints. Gravity is on and every joint moves, so both terms of the bias are nonzero.
Partial writes target environment 1, so environment 0 shows that worlds left untouched stay current.

Each test builds its own scene; only one simulation context can be alive.
"""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, SteelSolverCfg

from isaaclab.sim import SimulationCfg
from isaaclab.test.utils import DeviceScope, launch_test_simulation, test_devices

launch_test_simulation(SimulationCfg(physics=NewtonCfg()))

import importlib
from collections.abc import Iterator
from contextlib import contextmanager

import newton
import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.assets import Articulation
from isaaclab_newton.physics import NewtonSolverCfg
from newton.selection import ArticulationView
from newton.solvers import SolverBase
from newton_test_utils import local_usd, newton_sim_cfg, spawn_assets

import isaaclab.utils.math as math_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, BaseArticulationData
from isaaclab.sim import SimulationContext, build_simulation_context

pytestmark = [pytest.mark.integration, pytest.mark.kitless]

_GRAVITY = (0.0, 0.0, -9.81)

_DYNAMICS_KINDS = {SolverBase.ObservableKind.MASS_MATRIX, SolverBase.ObservableKind.GENERALIZED_BIAS}
"""Solver observables that ``enable_dynamics`` requests."""

_LEG_PUBLIC_JOINT_NAMES = ("LF_KFE", "RH_HAA", "LF_HAA", "RH_KFE", "LF_HFE", "RH_HFE")
"""Public order that permutes ``floating_two_leg.usda``'s backend joints; it is not its own inverse."""

_RTOL = 1e-4
"""Error bound relative to the largest reference entry of each instance; the bias bound has a floor of 1 N."""

_SOLVERS = [pytest.param(MJWarpSolverCfg, id="mjwarp"), pytest.param(SteelSolverCfg, id="steel")]

_FD_STEP = 2.0e-2
"""Central-difference step along the motion [s]."""

_FD_TOL = 3e-3
"""Error bound of a finite-difference check, relative to the scale of the checked terms. At ``_FD_STEP`` the
float32 ``mass_matrix`` differences leave a skew-symmetry residual of about 1e-3 of that scale; smaller steps raise it
(round-off) and larger ones too (truncation)."""


def _articulation_cfgs(**dynamics) -> dict[str, ArticulationCfg]:
    """Return the scene's two articulations, with ``dynamics`` (``enable_dynamics``, if given) on both."""
    return {
        "chain": ArticulationCfg(
            prim_path="/World/Env_[^/]*/Chain",
            spawn=local_usd("fixed_spatial_chain.usda"),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
            # implicit drives: Steel's step matrix adds dt * K terms that the published mass matrix must exclude
            actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=50.0, damping=5.0, armature=0.05)},
            **dynamics,
        ),
        "legs": ArticulationCfg(
            prim_path="/World/Env_[^/]*/Legs",
            spawn=local_usd("floating_two_leg.usda"),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 2.0, 1.0)),
            actuators={
                "legs": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=10.0, damping=1.0, armature=0.01)
            },
            joint_ordering=_LEG_PUBLIC_JOINT_NAMES,
            **dynamics,
        ),
    }


@contextmanager
def _scene(
    device: str, solver_cfg: NewtonSolverCfg, **dynamics
) -> Iterator[tuple[SimulationContext, dict[str, Articulation]]]:
    """Build, reset and yield the two-articulation scene on ``solver_cfg``, stepping through a CUDA graph."""
    sim_cfg = newton_sim_cfg(device, gravity=_GRAVITY, solver_cfg=solver_cfg, use_cuda_graph=True)
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        articulations = spawn_assets(_articulation_cfgs(**dynamics))
        sim.reset()
        yield sim, articulations


def _write_moving_state(articulations: dict[str, Articulation], seed: int, env_ids: list[int] | None = None) -> None:
    """Write random joint positions in the middle half of the limits, random joint velocities, and a spinning root.

    Args:
        articulations: Articulations to write.
        seed: Seed of the random state.
        env_ids: Environments to write. Defaults to all.
    """
    generator = torch.Generator().manual_seed(seed)
    for articulation in articulations.values():
        device = articulation.device
        rows = list(range(articulation.num_instances)) if env_ids is None else env_ids
        shape = (len(rows), articulation.num_joints)
        lower = articulation.data.joint_pos_limits_lower.torch[rows]
        upper = articulation.data.joint_pos_limits_upper.torch[rows]
        position = lower + (upper - lower) * (0.25 + 0.5 * torch.rand(shape, generator=generator).to(device))
        velocity = 2.0 * torch.rand(shape, generator=generator).to(device) - 1.0
        articulation.write_joint_position_to_sim_index(position=position, env_ids=rows)
        articulation.write_joint_velocity_to_sim_index(velocity=velocity, env_ids=rows)
        if not articulation.is_fixed_base:
            # [linear, angular] [m/s, rad/s]: the free joint contributes Coriolis terms too
            root_velocity = torch.tensor([[0.3, -0.2, 0.1, 1.0, -0.5, 0.8]], device=device).repeat(len(rows), 1)
            articulation.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=rows)


def _live_newton_state(articulation: Articulation) -> tuple[newton.Model, newton.State, np.ndarray, np.ndarray]:
    """Return Newton's model, a scratch state after forward kinematics of the live ``joint_q`` and ``joint_qd``, and
    where ``articulation``'s public DoFs live in Newton's layouts.

    Returns:
        The model, the state, the model articulation of each instance ``(num_instances,)``, and the articulation-local
        DoF of each public DoF ``(num_dofs,)``: the floating-base DoFs first, then the joints mapped through the public
        joint order.
    """
    backend = SimulationContext.instance().backend_manager.backend
    model = backend.model
    state = model.state()
    wp.copy(state.joint_q, backend.state_0.joint_q)
    wp.copy(state.joint_qd, backend.state_0.joint_qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    num_base_dofs = articulation.num_base_dofs
    joint_u2b = np.arange(articulation.num_joints)
    if articulation.joint_ordering is not None:
        joint_u2b = np.asarray(articulation.joint_ordering.user_to_backend_indices)
    # every joint of these fixtures has one DoF, so a backend joint index is also its backend DoF index
    dofs = np.concatenate([np.arange(num_base_dofs), num_base_dofs + joint_u2b])
    art_ids = np.flatnonzero(articulation.root_view.get_model_articulation_mask().numpy())
    assert art_ids.shape == (articulation.num_instances,)
    return model, state, art_ids, dofs


def _reference_dynamics(articulation: Articulation) -> tuple[np.ndarray, np.ndarray]:
    """Return Newton's ``M(q)`` and ``b(q, q_dot)`` at the live joint state, in the articulation's public DoF order.

    ``M`` comes from ``eval_mass_matrix`` (armature included) and ``b`` is ``gravity_force + coriolis_force`` of
    ``eval_inverse_dynamics_passive``, both evaluated on a scratch state after forward kinematics of the live
    ``joint_q`` and ``joint_qd``. Each instance's rows are those of its model articulation: the floating-base DoFs
    first, then the joints mapped through the public joint order.

    Returns:
        ``M`` of shape (num_instances, num_dofs, num_dofs) and ``b`` of shape (num_instances, num_dofs), where
        ``num_dofs`` is ``num_joints + num_base_dofs``.
    """
    model, state, art_ids, dofs = _live_newton_state(articulation)
    max_dofs = model.max_dofs_per_articulation
    mass_matrix = wp.zeros((model.articulation_count, max_dofs, max_dofs), dtype=wp.float32, device=model.device)
    gravity = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)
    coriolis = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)
    newton.eval_mass_matrix(model, state, H=mass_matrix)
    newton.eval_inverse_dynamics_passive(model, state, gravity_force=gravity, coriolis_force=coriolis)

    art_start, qd_start = model.articulation_start.numpy(), model.joint_qd_start.numpy()
    bias = gravity.numpy() + coriolis.numpy()
    M = mass_matrix.numpy()[art_ids][:, dofs][:, :, dofs]
    b = np.stack([bias[qd_start[art_start[art]] + dofs] for art in art_ids])
    return M, b


def _assert_matches_reference(articulation: Articulation, M: np.ndarray, b: np.ndarray, phase: str) -> None:
    """Assert the ``M`` and ``b`` read from ``articulation`` equal the reference at the live state, per instance."""
    M_ref, b_ref = _reference_dynamics(articulation)
    assert M.shape == M_ref.shape and b.shape == b_ref.shape, (phase, M.shape, b.shape)
    for env in range(articulation.num_instances):
        M_err, M_bound = np.abs(M[env] - M_ref[env]).max(), _RTOL * np.abs(M_ref[env]).max()
        b_err, b_bound = np.abs(b[env] - b_ref[env]).max(), _RTOL * max(1.0, np.abs(b_ref[env]).max())
        assert M_err <= M_bound, f"{phase}: env {env} mass_matrix error {M_err:.3e} > {M_bound:.3e}"
        assert b_err <= b_bound, f"{phase}: env {env} generalized_bias_forces error {b_err:.3e} > {b_bound:.3e}"


def _read_dynamics(articulation: Articulation) -> tuple[np.ndarray, np.ndarray]:
    """Read ``mass_matrix`` and ``generalized_bias_forces`` as float64 host arrays, checking their shape and dtype."""
    num_dofs = articulation.num_joints + articulation.num_base_dofs
    M, b = articulation.data.mass_matrix.torch, articulation.data.generalized_bias_forces.torch
    assert M.shape == (articulation.num_instances, num_dofs, num_dofs) and M.dtype == torch.float32
    assert b.shape == (articulation.num_instances, num_dofs) and b.dtype == torch.float32
    return M.double().cpu().numpy(), b.double().cpu().numpy()


@contextmanager
def _no_dynamics_evaluation(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Make every Newton Jacobian, mass-matrix and inverse-dynamics evaluation raise while the context is open.

    The solver's own forward stays available: it is how published values refresh after a write.
    """

    def forbid(name: str):
        def evaluate(*args, **kwargs):
            raise AssertionError(f"{name} evaluated although the solver publishes the dynamics")

        return evaluate

    with monkeypatch.context() as patch:
        for name in ("eval_jacobian", "eval_mass_matrix", "eval_inverse_dynamics_passive"):
            patch.setattr(newton, name, forbid(f"newton.{name}"))
            patch.setattr(ArticulationView, name, forbid(f"ArticulationView.{name}"))
        yield


def _read_coriolis(articulation: Articulation) -> np.ndarray:
    """Read ``coriolis_matrix`` as a float64 host array, checking its shape and dtype against ``mass_matrix``."""
    num_dofs = articulation.num_joints + articulation.num_base_dofs
    C = articulation.data.coriolis_matrix.torch
    assert C.shape == (articulation.num_instances, num_dofs, num_dofs) and C.dtype == torch.float32, (C.shape, C.dtype)
    assert C.shape == articulation.data.mass_matrix.torch.shape
    return C.double().cpu().numpy()


def _generalized_velocity(articulation: Articulation) -> torch.Tensor:
    """Return the generalized velocity in the DoF order of ``mass_matrix``, float64: a floating base's center-of-mass
    twist ``[linear, angular]`` in world axes, then ``joint_vel``."""
    velocity = articulation.data.joint_vel.torch
    if not articulation.is_fixed_base:
        velocity = torch.cat([articulation.data.root_com_vel_w.torch, velocity], dim=1)
    return velocity.double()


def _reference_coriolis(articulation: Articulation) -> np.ndarray:
    """Return Newton's ``eval_coriolis_matrix`` at the live joint state, gathered like :func:`_reference_dynamics`."""
    model, state, art_ids, dofs = _live_newton_state(articulation)
    return newton.eval_coriolis_matrix(model, state).numpy()[art_ids][:, dofs][:, :, dofs]


def _assert_coriolis_closes_bias(articulations: dict[str, Articulation], phase: str) -> None:
    """Assert ``coriolis_matrix @ v + gravity_compensation_forces == generalized_bias_forces`` per instance, with the
    Coriolis term of some instance ten times its error bound, so that a zero ``coriolis_matrix`` fails."""
    for name, articulation in articulations.items():
        C = _read_coriolis(articulation)
        g = articulation.data.gravity_compensation_forces.torch.double().cpu().numpy()
        b = articulation.data.generalized_bias_forces.torch.double().cpu().numpy()
        Cv = np.einsum("eij,ej->ei", C, _generalized_velocity(articulation).cpu().numpy())
        significance = 0.0
        for env in range(articulation.num_instances):
            error, bound = np.abs(Cv[env] + g[env] - b[env]).max(), _RTOL * max(1.0, np.abs(b[env]).max())
            assert error <= bound, f"{name} {phase}: env {env} |C v + g - b| {error:.3e} > {bound:.3e}"
            significance = max(significance, np.abs(Cv[env]).max() / bound)
        assert significance > 10.0, f"{name} {phase}: the Coriolis term is within {significance:.1f} error bounds"


def _mass_matrix_dot(articulations: dict[str, Articulation]) -> dict[str, np.ndarray]:
    """Return ``M_dot`` of each articulation along its current motion, by Richardson-extrapolated central differences
    of ``mass_matrix``: ``D(h) = (M(+h) - M(-h)) / 2h`` and ``(4 D(h) - D(2h)) / 3``.

    Each step writes the joint positions ``q + h q_dot`` and, for a floating base, the root link pose moved along the
    root twist: the position by ``h (v_c - w x (c - p))``, with ``c`` the center of mass and ``p`` the link origin, and
    the orientation by ``exp(h w)``. The joint velocities stay as they are; the joint state is left at the last step.
    """
    motion = {}
    for name, articulation in articulations.items():
        data = articulation.data
        q, qd = (x.torch.clone().double() for x in (data.joint_pos, data.joint_vel))
        root = None
        if not articulation.is_fixed_base:
            pose, com, twist = (
                x.torch.clone().double() for x in (data.root_link_pose_w, data.root_com_pos_w, data.root_com_vel_w)
            )
            root = (pose, twist[:, :3] - torch.cross(twist[:, 3:], com - pose[:, :3], dim=1), twist[:, 3:])
        motion[name] = (q, qd, root)

    mass_matrix = {}
    for step in (_FD_STEP, -_FD_STEP, 2.0 * _FD_STEP, -2.0 * _FD_STEP):
        for name, articulation in articulations.items():
            q, qd, root = motion[name]
            articulation.write_joint_position_to_sim_index(position=(q + step * qd).float())
            if root is not None:
                pose, link_vel, w = root
                moved = torch.cat([pose[:, :3] + step * link_vel, math_utils.quat_box_plus(pose[:, 3:], step * w)], 1)
                articulation.write_root_link_pose_to_sim_index(root_pose=moved.float())
        for name, articulation in articulations.items():
            mass_matrix[name, step] = articulation.data.mass_matrix.torch.double().cpu().numpy()

    def difference(name, h):
        return (mass_matrix[name, h] - mass_matrix[name, -h]) / (2.0 * h)

    return {name: (4.0 * difference(name, _FD_STEP) - difference(name, 2.0 * _FD_STEP)) / 3.0 for name in articulations}


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("solver_cfg", _SOLVERS)
def test_published_dynamics_follow_steps_writes_and_mass_changes(
    device: str, solver_cfg: type[NewtonSolverCfg], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``enable_dynamics``, the accessors read the solver's published dynamics, current at every boundary.

    The solver is asked for the mass matrix and the generalized bias, and reading the accessors evaluates nothing.
    Their values equal the reference dynamics at the live state, per instance:

    * after physics steps from a moving state;
    * after a joint write to environment 1 with no manual ``forward()``: the accessors refresh the written world,
      and environment 0 keeps the values of its unchanged state;
    * after a link-mass change in environment 1 through the model-change path, with the kinematics already current.
    """
    with _scene(device, solver_cfg(), enable_dynamics=True) as (sim, articulations):
        requested = sim.backend_manager.backend.solver_observables
        assert requested is not None and set(requested.kinds) >= _DYNAMICS_KINDS

        _write_moving_state(articulations, seed=0)
        for _ in range(3):
            sim.step(render=False)
        stepped_bias = {}
        for name, articulation in articulations.items():
            with _no_dynamics_evaluation(monkeypatch):
                M, b = _read_dynamics(articulation)
            _assert_matches_reference(articulation, M, b, f"{name} after steps")
            assert np.abs(b).max() > 1e-2, f"{name}: the bias is all-zero"
            stepped_bias[name] = b

        _write_moving_state(articulations, seed=1, env_ids=[1])
        for name, articulation in articulations.items():
            with _no_dynamics_evaluation(monkeypatch):
                M, b = _read_dynamics(articulation)
            _assert_matches_reference(articulation, M, b, f"{name} after a write")
            changed = np.abs(b[1] - stepped_bias[name][1]).max()
            assert changed > 1e-2, f"{name}: the write left environment 1's bias unchanged"

        chain = articulations["chain"]
        M_0, b_0 = _read_dynamics(chain)
        link = chain.body_names.index("Link_5")
        masses = chain.data.body_mass.torch[1:2, link : link + 1] * 3.0
        chain.set_masses_index(masses=masses, body_ids=[link], env_ids=[1])
        with _no_dynamics_evaluation(monkeypatch):
            M, b = _read_dynamics(chain)
        _assert_matches_reference(chain, M, b, "chain after a mass change")
        assert np.abs(M[1] - M_0[1]).max() > 1e-2, "the mass change left environment 1's mass matrix unchanged"
        assert np.abs(b[1] - b_0[1]).max() > 1e-2, "the mass change left environment 1's bias unchanged"


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_dynamics_without_enable_dynamics_evaluate_newton(device: str) -> None:
    """Without ``enable_dynamics`` (the default), nothing extra is requested from the solver and both accessors
    evaluate Newton's dynamics, equal to the reference after physics steps and after a partial joint write."""
    assert ArticulationCfg().enable_dynamics is False
    with _scene(device, MJWarpSolverCfg()) as (sim, articulations):
        requested = sim.backend_manager.backend.solver_observables
        assert requested is None or not _DYNAMICS_KINDS & set(requested.kinds)

        _write_moving_state(articulations, seed=0)
        for _ in range(3):
            sim.step(render=False)
        for name, articulation in articulations.items():
            M, b = _read_dynamics(articulation)
            _assert_matches_reference(articulation, M, b, f"{name} after steps")

        _write_moving_state(articulations, seed=1, env_ids=[1])
        for name, articulation in articulations.items():
            M, b = _read_dynamics(articulation)
            _assert_matches_reference(articulation, M, b, f"{name} after a write")


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize(
    ("solver_cfg", "enable_dynamics"),
    [
        pytest.param(MJWarpSolverCfg, True, id="mjwarp-published"),
        pytest.param(SteelSolverCfg, True, id="steel-published"),
        pytest.param(MJWarpSolverCfg, False, id="evaluated"),
    ],
)
def test_coriolis_matrix_closes_the_bias(device: str, solver_cfg: type[NewtonSolverCfg], enable_dynamics: bool) -> None:
    """``coriolis_matrix @ v + gravity_compensation_forces`` equals ``generalized_bias_forces``, whether the solver
    publishes the bias (``enable_dynamics``) or Newton evaluates it: after physics steps from a moving state, and after
    a joint write to environment 1 with no manual ``forward()``."""
    with _scene(device, solver_cfg(), enable_dynamics=enable_dynamics) as (sim, articulations):
        _write_moving_state(articulations, seed=0)
        for _ in range(3):
            sim.step(render=False)
        _assert_coriolis_closes_bias(articulations, "after steps")

        _write_moving_state(articulations, seed=1, env_ids=[1])
        _assert_coriolis_closes_bias(articulations, "after a write")


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_coriolis_matrix_layout_and_skew_symmetry(device: str) -> None:
    """``coriolis_matrix`` has the layout of ``mass_matrix``: it equals Newton's ``eval_coriolis_matrix`` gathered
    like the mass matrix, floating-base DoFs first and the legs' public joint order permuting their backend joints.
    ``M_dot - 2 C`` is skew-symmetric, with ``M_dot`` from central differences of ``mass_matrix`` along the motion."""
    with _scene(device, MJWarpSolverCfg()) as (_sim, articulations):
        _write_moving_state(articulations, seed=2)
        coriolis = {}
        for name, articulation in articulations.items():
            C, C_ref = _read_coriolis(articulation), _reference_coriolis(articulation)
            assert C.shape == C_ref.shape, (name, C.shape, C_ref.shape)
            for env in range(articulation.num_instances):
                error, bound = np.abs(C[env] - C_ref[env]).max(), _RTOL * max(1.0, np.abs(C_ref[env]).max())
                assert error <= bound, f"{name}: env {env} coriolis_matrix error {error:.3e} > {bound:.3e}"
            coriolis[name] = C

        for name, M_dot in _mass_matrix_dot(articulations).items():
            for env in range(M_dot.shape[0]):
                S = M_dot[env] - 2.0 * coriolis[name][env]
                error = np.abs(S + S.T).max()
                bound = _FD_TOL * (np.abs(M_dot[env]).max() + 2.0 * np.abs(coriolis[name][env]).max())
                assert np.abs(M_dot[env]).max() > 1e-3, f"{name}: env {env} M_dot is zero"
                assert error <= bound, f"{name}: env {env} |S + S^T| {error:.3e} > {bound:.3e}"


def test_coriolis_matrix_defaults_to_not_implemented() -> None:
    """Backends other than Newton inherit the base default, which raises ``NotImplementedError`` naming the Newton
    backend.

    The PhysX and OV data classes need Isaac Sim or ovphysx to import, so a minimal ``BaseArticulationData`` subclass
    stands in for them; those that do import must not override the default.
    """
    abstract = dict.fromkeys(BaseArticulationData.__abstractmethods__)
    data = type("MinimalArticulationData", (BaseArticulationData,), abstract)(root_view=None, device="cpu")
    message = r"coriolis_matrix is supported only by the Newton backend \(isaaclab_newton\)"
    with pytest.raises(NotImplementedError, match=message):
        _ = data.coriolis_matrix

    for package in ("isaaclab_isaacsim", "isaaclab_ov"):
        try:
            backend_data = importlib.import_module(f"{package}.assets.articulation.articulation_data").ArticulationData
        except ImportError:
            continue
        assert backend_data.coriolis_matrix is BaseArticulationData.coriolis_matrix, package
