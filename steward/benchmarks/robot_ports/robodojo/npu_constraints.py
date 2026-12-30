"""Projected Gauss-Seidel on Ascend for the general RoboDojo layouts.

MuJoCo 4 prepares the current mass, bias and contact Jacobians. The NPU
solves for the forces and updates velocity. The host applies the velocity
to generalized coordinates, including free-joint quaternions.
"""
import ctypes
import hashlib
import os
from pathlib import Path

import mujoco as mj
import numpy as np


def _constraints(jac, inverse, reference, regularizer, friction, count):
    """Pack sparse rows. Friction-loss rows have a finite box, pyramid edges are unilateral."""
    response = jac @ inverse
    diagonal = (jac*response).sum(axis=1) + regularizer
    if np.any(diagonal <= 0):
        raise ValueError("Nonpositive X5 constraint diagonal")
    i, j = np.nonzero((jac != 0) | (response != 0))
    sizes = np.bincount(i, minlength=len(jac))
    starts = np.cumsum(6 + sizes*3) - (6 + sizes*3)
    rows = np.empty(6*len(jac) + 3*len(i), dtype=np.float32)
    lower = np.zeros(len(jac))
    upper = np.full(len(jac), np.finfo(np.float32).max)
    lower[:count], upper[:count] = -friction[:count], friction[:count]
    rows[starts[:, None] + np.arange(6)] = np.column_stack(
        (sizes, reference, regularizer, 1/diagonal, lower, upper))
    offsets = 6*(i+1) + 3*np.arange(len(i))
    rows[offsets[:, None] + np.arange(3)] = np.column_stack((j, jac[i, j], response[i, j]))
    return rows


def drive_damping(model, data):
    """A servo at its force limit has zero incremental velocity feedback."""
    damping = model.dof_damping.copy()
    indices = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    low, high = model.actuator_forcerange.T
    active = ((model.actuator_forcelimited == 0)
              | ((low < data.actuator_force) & (data.actuator_force < high)))
    damping[indices] -= active * model.actuator_biasprm[:, 2]
    return damping


class PadFriction:
    """Static friction across an opposed pair of finite X5 pads, in the same solve as contact."""

    def __init__(self, model, *, elastic=(), full_grip=(), thin_walls=(), cone_only=(), smooth_shells=()):
        self.smooth_shells = set(smooth_shells)
        self.elastic = set(elastic)
        self.full_grip = set(full_grip)
        self.thin_walls = set(thin_walls)
        self.pads = {}
        self.slip = {}
        for side in "LR":
            for j in "78":
                body = model.body(side+"_link"+j)
                self.pads[body.id] = (side, j, model.actuator(side+"_joint"+j).id)
        self.free = set()
        # MuJoCo 4.0.0 enum equality is asymmetric against NumPy integer scalars.
        round_types = {int(kind) for kind in (mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_SPHERE,
                                              mj.mjtGeom.mjGEOM_ELLIPSOID)}
        for body in model.jnt_bodyid[model.jnt_type == mj.mjtJoint.mjJNT_FREE]:
            # Analytic round contacts use the ordinary rolling and torsion cone.
            if model.body_geomnum[body] == 1 and int(model.geom_type[model.body_geomadr[body]]) in round_types:
                continue
            self.free.add(body)
        self.free.difference_update(cone_only)

    def rows(self, model, data):
        # A patch exists only while both finger surfaces are loaded by the same body.
        hits = {}
        for index, (a, b) in enumerate(model.geom_bodyid[data.contact.geom]):
            if a not in self.pads and b not in self.pads:
                continue
            contact = data.contact[index]
            if b in self.pads:
                a, b = b, a
            if b not in self.free or contact.dist > 0:
                continue
            side, j, actuator = self.pads[a]
            load = -data.actuator_force[actuator]
            if load > 0:
                hits.setdefault((side, b), {})[j] = (a, contact.pos, load)
        rows, bounds, correction = [], [], []
        old, self.slip = self.slip, {}
        for (side, body), pair in hits.items():
            if len(pair) != 2:
                continue
            i, first, left = pair["7"]
            j, second, right = pair["8"]
            point = .5*(first+second)
            # Opposed friction forces support shear and a finite torque about the pinch.
            tangent = data.site(side).xmat.reshape(3, 3).T[[0, 2]]
            linear, angular = np.zeros((2, 3, model.nv))
            dl, da = np.empty_like(linear), np.empty_like(angular)
            mj.mj_jac(model, data, linear, angular, point, body)
            for finger in (i, j):
                mj.mj_jac(model, data, dl, da, point, finger)
                linear -= .5*dl
                angular -= .5*da
            patch = np.vstack((tangent @ linear, angular))
            rows.extend(patch)
            # A narrow shaft or band can load both finger surfaces fully.
            pressure = min(left, right) * (2 if body in self.full_grip else 1)
            if body in self.smooth_shells:
                # On a shallow shell, the effective contact area grows with load.
                # The extra patch can never use more than the weaker pad supplies.
                pressure *= min(pressure / 50., 1.)**2
            radius = .012
            if body in self.thin_walls:
                # A pinch across one lip supports less torque than opposing cup walls.
                radius = .0015 if np.linalg.norm(first-second) < .020 else .003
            bounds.extend(pressure * np.array([1., 1., radius, radius, radius]))
            if body not in self.elastic:
                correction.extend(np.zeros(5))
                continue
            # Stick over a bounded elastic displacement. Losing either contact clears it.
            drift = old.get((side, body), 0.) + patch @ data.qvel * model.opt.timestep
            limit = np.array([.001, .001, .06, .06, .06])
            slip = np.clip(drift, -limit, limit)
            self.slip[side, body] = slip
            correction.extend(slip*.4/model.opt.timestep)
        if rows:
            return np.array(rows), np.array(bounds), np.array(correction)
        return None


def pack(model, data, patch=None):
    """Use one implicit response for both contact impulses and velocity integration."""
    n = model.nv
    if data.ne or data.xfrc_applied.any():
        raise ValueError("X5 contact solver requires no equalities or external body wrenches")
    mass = np.empty((n, n))
    mj.mj_fullM(model, data, mass)
    dt = model.opt.timestep
    # J must see the same (M + dt D) inverse as the integrator, including for saturated drives.
    mass.flat[::n+1] += dt*drive_damping(model, data)
    inverse = np.linalg.inv(mass)
    force = data.qfrc_actuator + data.qfrc_passive + data.qfrc_applied - data.qfrc_bias
    jac = data.efc_J.reshape(data.nefc, n)
    if patch is None:
        rows = _constraints(jac, inverse, data.efc_aref, data.efc_R, data.efc_frictionloss, data.nf)
    else:
        extra, limits, correction = patch
        # The slip correction shares the same finite force and torque bounds.
        rows = _constraints(np.vstack([extra, jac]), inverse,
                            np.r_[-(extra @ data.qvel + correction)/dt, data.efc_aref],
                            np.r_[np.full(len(limits), .002), data.efc_R],
                            np.r_[limits, data.efc_frictionloss], data.nf+len(limits))
    # advance_contacts_v1 takes separate contact and integration matrix slots.
    values = np.concatenate(([dt], data.qvel, force, inverse.ravel(), inverse.ravel(), rows), dtype=np.float32)
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite X5 constraint inputs")
    return values


class NpuConstraints:
    """Advance one 4 ms tick with pyramidal friction and implicit drive damping."""

    def __init__(self, model, device, *, pads=False, elastic=(), full_grip=(), thin_walls=(),
                 cone_only=(), smooth_shells=()):
        import torch

        if device != torch.device("npu:0") or not torch.npu.is_available():
            raise ValueError("Select one visible Ascend card for X5 constraints")
        if not 0 < model.nv <= 512 or model.na or model.neq or model.opt.timestep != .004:
            raise ValueError("Expected an X5 model with at most 512 velocities and stateless drives at 250 Hz")
        if not mj.__version__.startswith("4."):
            raise RuntimeError("The general X5 solver requires MuJoCo 4")
        path = Path(os.environ["STEWARD_NPU_DYNAMICS"]).resolve().with_name("constraints.so")
        if not path.is_file():
            raise FileNotFoundError("Rebuild constraints.so with build_dynamics.sh next to dynamics.so")
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.kernel = ctypes.CDLL(str(path)).advance_contacts_v1
        self.kernel.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*2
        self.kernel.restype = ctypes.c_int
        self.device, self.model = device, model
        model.opt.cone = mj.mjtCone.mjCONE_PYRAMIDAL
        model.opt.jacobian = mj.mjtJacobian.mjJAC_DENSE
        self.pads = (PadFriction(model, elastic=elastic, full_grip=full_grip, thin_walls=thin_walls,
                                 cone_only=cone_only, smooth_shells=smooth_shells) if pads else None)
        self.patch_rows = 0
        self.ticks = self.rows = self.sweeps = self.capped = 0

    def refresh(self, data):
        """Refresh camera mounts, bodies and contacts without advancing time."""
        mj.mj_fwdPosition(self.model, data)
        mj.mj_fwdVelocity(self.model, data)

    def step(self, data):
        import torch

        model = self.model
        self.refresh(data)
        mj.mj_fwdActuation(model, data)
        patch = self.pads.rows(model, data) if self.pads else None
        added = 0 if patch is None else len(patch[1])
        n, rows = model.nv, data.nefc+added
        packed = torch.from_numpy(pack(model, data, patch)).to(self.device)
        result = torch.full((3*n + rows + 2,), float("nan"), dtype=torch.float32, device=self.device)
        stream = torch.npu.current_stream(self.device)
        if self.kernel(stream.npu_stream, packed.data_ptr(), result.data_ptr(), n, rows):
            raise RuntimeError("Ascend rejected X5 contact buffers")
        out = result.cpu().numpy()
        if not np.isfinite(out).all() or out[-1] != rows+1 or not (0 < out[-2] <= 256 if rows else out[-2] == 0):
            raise RuntimeError(f"Invalid NPU contact solve at tick {self.ticks+1} with {rows} rows")
        data.qacc[:] = out[:n]
        data.qvel[:] = out[n:2*n]
        data.qfrc_constraint[:] = out[2*n:3*n]
        data.efc_force[:] = out[3*n+added:-2]
        self.patch_rows += added
        mj.mj_integratePos(model, data.qpos, data.qvel, model.opt.timestep)
        data.time += model.opt.timestep
        self.ticks += 1
        self.rows += rows
        self.sweeps += int(out[-2])
        self.capped += int(out[-2] == 256)

    def evidence(self):
        return dict(physics_device=str(self.device), physics_steps=self.ticks,
                    solver="ascendc-pyramidal-pgs", kernel_sha256=self.digest,
                    contact_inertia="implicit-drive", pad_friction_rows=self.patch_rows,
                    constraint_rows=self.rows, solver_sweeps=self.sweeps, sweep_limit_ticks=self.capped,
                    host_stages=["mujoco-kinematics-collision", "mass-and-jacobian", "actuation",
                                 "inverse-mass", "position-integration", "task-evaluation"])
