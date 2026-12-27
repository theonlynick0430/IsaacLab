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

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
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
    backend = SimulationContext.instance().backend_manager.backend
    model = backend.model
    state = model.state()
    wp.copy(state.joint_q, backend.state_0.joint_q)
    wp.copy(state.joint_qd, backend.state_0.joint_qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    max_dofs = model.max_dofs_per_articulation
    mass_matrix = wp.zeros((model.articulation_count, max_dofs, max_dofs), dtype=wp.float32, device=model.device)
    gravity = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)
    coriolis = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)
    newton.eval_mass_matrix(model, state, H=mass_matrix)
    newton.eval_inverse_dynamics_passive(model, state, gravity_force=gravity, coriolis_force=coriolis)

    num_base_dofs = articulation.num_base_dofs
    joint_u2b = np.arange(articulation.num_joints)
    if articulation.joint_ordering is not None:
        joint_u2b = np.asarray(articulation.joint_ordering.user_to_backend_indices)
    # every joint of these fixtures has one DoF, so a backend joint index is also its backend DoF index
    dofs = np.concatenate([np.arange(num_base_dofs), num_base_dofs + joint_u2b])
    art_ids = np.flatnonzero(articulation.root_view.get_model_articulation_mask().numpy())
    assert art_ids.shape == (articulation.num_instances,)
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
