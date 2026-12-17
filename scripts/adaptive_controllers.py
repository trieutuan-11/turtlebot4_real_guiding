#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Adaptive-Speed Human-Guiding Controllers for TurtleBot 4.

Provides 4 interchangeable HRI adaptive-speed control algorithms sharing a
common interface `compute(dist, human_v, robot_v, front_obs_dist, dt) -> float`:
  1. FFPController   ('ffp')   : Feedforward + Proportional Distance Control
                                 with soft deceleration envelope & asymmetric accel limit.
  2. FuzzyController ('fuzzy') : 20-rule Takagi-Sugeno / Mamdani-style Fuzzy Logic
                                 Controller (inputs: distance error e_d, human speed v_h).
  3. SFMController   ('sfm')   : Social Force Model / Virtual Spring-Damper Controller
                                 (goal driving + spring-damper HRI + obstacle repulsion).
  4. MPCController   ('mpc')   : Constrained Linear-Quadratic Model Predictive Control
                                 optimizing distance, pace matching, acceleration & jerk.
"""

import math
import numpy as np
from scipy.optimize import minimize


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(val, hi))


def _trimf(x: float, a: float, b: float, c: float) -> float:
    """Triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / max(b - a, 1e-9)
    return (c - x) / max(c - b, 1e-9)


def _trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Trapezoidal membership function."""
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / max(b - a, 1e-9)
    return (d - x) / max(d - c, 1e-9)


class BaseAdaptiveController:
    name = 'BASE'

    def __init__(
        self,
        target_dist: float = 1.8,
        lost_dist: float = 3.2,
        max_speed: float = 0.45,
        min_speed: float = 0.0,
        max_accel: float = 0.50,
        max_decel: float = 0.90,
    ):
        self.target_dist = target_dist
        self.lost_dist = lost_dist
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.max_accel = max_accel
        self.max_decel = max_decel
        self.prev_cmd_v = 0.0
        self.prev_accel = 0.0

    def reset(self, current_v: float = 0.0):
        self.prev_cmd_v = current_v
        self.prev_accel = 0.0

    def apply_slew_limit(self, target_v: float, dt: float) -> float:
        dv = target_v - self.prev_cmd_v
        max_up = self.max_accel * dt
        max_down = self.max_decel * dt
        if dv > max_up:
            cmd = self.prev_cmd_v + max_up
        elif dv < -max_down:
            cmd = self.prev_cmd_v - max_down
        else:
            cmd = target_v
        if abs(cmd) < 0.005 and target_v == 0.0:
            cmd = 0.0
        self.prev_accel = (cmd - self.prev_cmd_v) / max(dt, 1e-3)
        self.prev_cmd_v = cmd
        return cmd

    def brake_to_zero(self, dt: float) -> float:
        return self.apply_slew_limit(0.0, dt)

    def compute(
        self,
        dist: float,
        human_v: float,
        robot_v: float,
        front_obs_dist: float,
        dt: float,
        startup_nudge: bool = False,
    ) -> float:
        raise NotImplementedError


# ==============================================================================
# 1. Feedforward + Proportional Distance Controller (FF-P)
# ==============================================================================
class FFPController(BaseAdaptiveController):
    name = 'FF-P'

    def __init__(self, kp_dist: float = 0.35, **kwargs):
        super().__init__(**kwargs)
        self.kp_dist = kp_dist

    def compute(self, dist, human_v, robot_v, front_obs_dist, dt, startup_nudge=False):
        dist_error = dist - self.target_dist
        v_raw = human_v - self.kp_dist * dist_error

        # Smooth deceleration envelope approaching d_lost
        if dist > 2.5:
            envelope = max(0.0, (self.lost_dist - dist) / max(self.lost_dist - 2.5, 0.1))
            v_raw *= envelope

        if startup_nudge:
            v_raw = max(v_raw, 0.20)

        target_v = _clamp(v_raw, self.min_speed, self.max_speed)
        return self.apply_slew_limit(target_v, dt)


# ==============================================================================
# 2. Fuzzy Logic Controller (FLC — 20-Rule Zero-Order Sugeno)
# ==============================================================================
class FuzzyController(BaseAdaptiveController):
    """
    2-Input, 1-Output Fuzzy Logic Controller for HRI Speed Adaptation.
      Input 1: Distance error e_d = d - d*  -> {NB, NS, ZE, PS, PB}
      Input 2: Human speed v_h              -> {ST, SL, NM, FS}
      Inference: Min (Mamdani AND)
      Defuzzification: Weighted Average over 20 singleton speed consequents.
    """
    name = 'FUZZY'

    # Rule consequents (target speed in m/s): rows = e_d [NB, NS, ZE, PS, PB], cols = v_h [ST, SL, NM, FS]
    RULE_TABLE = np.array([
        [0.22, 0.34, 0.45, 0.45],  # NB: human very close (e_d <= -0.5 m)
        [0.10, 0.28, 0.42, 0.45],  # NS: human slightly close (e_d ~ -0.25 m)
        [0.00, 0.20, 0.35, 0.45],  # ZE: ideal social distance (e_d ~ 0.0 m)
        [0.00, 0.10, 0.22, 0.36],  # PS: human lagging slightly (e_d ~ +0.40 m)
        [0.00, 0.00, 0.06, 0.15],  # PB: human lagging far behind (e_d >= +1.0 m)
    ], dtype=float)

    def _fuzzify_dist_error(self, e_d: float):
        return [
            _trapmf(e_d, -10.0, -10.0, -0.55, -0.25),  # NB
            _trimf(e_d, -0.55, -0.25, 0.0),            # NS
            _trimf(e_d, -0.25, 0.0, 0.35),             # ZE
            _trimf(e_d, 0.0, 0.40, 0.95),              # PS
            _trapmf(e_d, 0.45, 0.95, 10.0, 10.0),      # PB
        ]

    def _fuzzify_human_speed(self, v_h: float):
        return [
            _trapmf(v_h, -1.0, -1.0, 0.04, 0.16),      # ST (Stopped / Very Slow)
            _trimf(v_h, 0.05, 0.20, 0.34),             # SL (Slow)
            _trimf(v_h, 0.20, 0.35, 0.50),             # NM (Normal)
            _trapmf(v_h, 0.36, 0.52, 5.0, 5.0),        # FS (Fast)
        ]

    def compute(self, dist, human_v, robot_v, front_obs_dist, dt, startup_nudge=False):
        e_d = dist - self.target_dist
        mu_d = self._fuzzify_dist_error(e_d)
        mu_v = self._fuzzify_human_speed(human_v)

        num = 0.0
        den = 0.0
        for i in range(5):
            if mu_d[i] <= 0.0:
                continue
            for j in range(4):
                w = min(mu_d[i], mu_v[j])
                if w > 0.0:
                    num += w * self.RULE_TABLE[i, j]
                    den += w

        v_fuzzy = (num / den) if den > 1e-9 else 0.0

        # Scale with max_speed if user overrides max_speed != 0.45
        if self.max_speed != 0.45:
            v_fuzzy *= (self.max_speed / 0.45)

        if startup_nudge:
            v_fuzzy = max(v_fuzzy, 0.20)

        target_v = _clamp(v_fuzzy, self.min_speed, self.max_speed)
        return self.apply_slew_limit(target_v, dt)


# ==============================================================================
# 3. Social Force Model / Virtual Spring-Damper Controller (SFM)
# ==============================================================================
class SFMController(BaseAdaptiveController):
    """
    Social Force Model + Virtual Spring-Damper HRI Controller.
      F_total = F_goal + F_spring(d - d*) + F_damper(v_r - v_h) + F_obstacle(d_front)
      a_cmd   = clamp(F_total / m, -a_decel, +a_accel)
      v_cmd   = clamp(v_prev + a_cmd * dt, 0, v_max)
    Critically damped spring-damper tuning avoids oscillations while naturally
    integrating human pacing and front obstacle repulsion.
    """
    name = 'SFM'

    def __init__(
        self,
        tau_goal: float = 1.0,
        k_spring: float = 0.55,
        c_damper: float = 0.55,
        obs_amp: float = 1.2,
        obs_range: float = 0.40,
        obs_safe_dist: float = 1.10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.tau_goal = tau_goal
        self.k_spring = k_spring
        self.c_damper = c_damper
        self.obs_amp = obs_amp
        self.obs_range = obs_range
        self.obs_safe_dist = obs_safe_dist

    def compute(self, dist, human_v, robot_v, front_obs_dist, dt, startup_nudge=False):
        v_curr = self.prev_cmd_v
        v_des = min(human_v, self.max_speed)
        if startup_nudge:
            v_des = max(v_des, 0.22)

        # 1. Goal driving force towards paired walking velocity
        f_goal = (v_des - v_curr) / max(self.tau_goal, 0.1)

        # 2. Virtual Spring-Damper social tether centered at d* = 1.8 m
        e_d = dist - self.target_dist
        f_spring = -self.k_spring * e_d
        f_damper = -self.c_damper * (v_curr - human_v)

        # 3. Exponential repulsive social force from front obstacles (Helbing SFM)
        f_obs = 0.0
        if front_obs_dist < 1.80:
            exponent = _clamp((self.obs_safe_dist - front_obs_dist) / self.obs_range, -10.0, 3.0)
            f_obs = -self.obs_amp * math.exp(exponent)

        a_cmd = _clamp(f_goal + f_spring + f_damper + f_obs, -self.max_decel, self.max_accel)
        v_next = _clamp(v_curr + a_cmd * dt, self.min_speed, self.max_speed)

        self.prev_accel = (v_next - self.prev_cmd_v) / max(dt, 1e-3)
        self.prev_cmd_v = v_next
        return v_next


# ==============================================================================
# 4. Constrained Linear-Quadratic Model Predictive Control (MPC)
# ==============================================================================
class MPCController(BaseAdaptiveController):
    """
    Finite-Horizon Constrained MPC optimizing:
      min_{a_0..a_{N-1}} sum_i [ w_d*(d_i - d*)^2 + w_v*(v_i - v_h)^2
                                + w_a*a_i^2 + w_j*(a_i - a_{i-1})^2 ]
      subject to: -a_decel <= a_i <= a_accel,  0 <= v_i <= v_max.
    Precomputes linear prediction matrices for fast real-time execution (~1 ms).
    """
    name = 'MPC'

    def __init__(
        self,
        horizon: int = 12,
        dt_pred: float = 0.1,
        w_dist: float = 6.5,
        w_vel: float = 8.5,
        w_accel: float = 0.25,
        w_jerk: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.N = horizon
        self.dt_pred = dt_pred
        self.w_dist = w_dist
        self.w_vel = w_vel
        self.w_accel = w_accel
        self.w_jerk = w_jerk

        # Precompute linear prediction matrices:
        #   v_vec = v0 * 1 + M_v @ a_vec
        #   d_vec = d0 * 1 + (v0 - v_h) * t_vec + M_d @ a_vec
        N = self.N
        dt = self.dt_pred
        self.t_vec = np.arange(1, N + 1, dtype=float) * dt
        self.M_v = np.tril(np.ones((N, N), dtype=float)) * dt
        self.M_d = np.zeros((N, N), dtype=float)
        for i in range(N):
            for j in range(i + 1):
                # step j acceleration contributes (i - j + 0.5)*dt^2 to d_{i+1}
                self.M_d[i, j] = (i - j + 0.5) * (dt ** 2)

        # Jerk difference matrix: D_j @ a - [a_prev, 0, ..., 0]^T
        self.D_j = np.eye(N, dtype=float)
        for i in range(1, N):
            self.D_j[i, i - 1] = -1.0

        # Precompute constant Hessian (2 * H_mat) for quadratic cost
        self.H_mat = (
            self.w_dist * (self.M_d.T @ self.M_d)
            + self.w_vel * (self.M_v.T @ self.M_v)
            + self.w_accel * np.eye(N, dtype=float)
            + self.w_jerk * (self.D_j.T @ self.D_j)
        )
        self.bounds = [(-self.max_decel, self.max_accel)] * N
        self.warm_a = np.zeros(N, dtype=float)

    def reset(self, current_v: float = 0.0):
        super().reset(current_v)
        self.warm_a = np.zeros(self.N, dtype=float)

    def compute(self, dist, human_v, robot_v, front_obs_dist, dt, startup_nudge=False):
        v0 = self.prev_cmd_v
        v_ref_h = max(human_v, 0.20) if startup_nudge else human_v
        v_cap = self.max_speed
        if front_obs_dist < 1.15:
            v_cap = min(v_cap, 0.25)

        # Linear residuals independent of a_vec
        d_free = dist + (v0 - v_ref_h) * self.t_vec - self.target_dist
        v_free = v0 - min(v_ref_h, v_cap)
        j_bias = np.zeros(self.N, dtype=float)
        j_bias[0] = -self.prev_accel

        # Penalty weight for soft-exact velocity box constraints (keeps L-BFGS-B ultra fast <1ms)
        w_vlim = 120.0

        def cost_and_grad(a_vec):
            e_d = d_free + self.M_d @ a_vec
            e_v = v_free + self.M_v @ a_vec
            j_vec = self.D_j @ a_vec + j_bias
            v_pred = v0 + self.M_v @ a_vec

            # Soft-exact barrier for 0 <= v_pred <= v_cap
            v_over = np.maximum(0.0, v_pred - v_cap)
            v_under = np.minimum(0.0, v_pred - self.min_speed)

            cost = (
                self.w_dist * float(e_d @ e_d)
                + self.w_vel * float(e_v @ e_v)
                + self.w_accel * float(a_vec @ a_vec)
                + self.w_jerk * float(j_vec @ j_vec)
                + w_vlim * float(v_over @ v_over + v_under @ v_under)
            )
            grad = 2.0 * (
                self.w_dist * (self.M_d.T @ e_d)
                + self.w_vel * (self.M_v.T @ e_v)
                + self.w_accel * a_vec
                + self.w_jerk * (self.D_j.T @ j_vec)
                + w_vlim * (self.M_v.T @ (v_over + v_under))
            )
            return cost, grad

        res = minimize(
            cost_and_grad,
            self.warm_a,
            method='L-BFGS-B',
            jac=True,
            bounds=self.bounds,
            options={'maxiter': 25, 'ftol': 1e-6},
        )
        a_opt = res.x if res.success else self.warm_a

        # Receding horizon: apply first acceleration a_opt[0], shift warm start
        a0 = _clamp(float(a_opt[0]), -self.max_decel, self.max_accel)
        self.warm_a = np.concatenate([a_opt[1:], [a_opt[-1]]])

        v_next = _clamp(v0 + a0 * dt, self.min_speed, v_cap)
        self.prev_accel = (v_next - self.prev_cmd_v) / max(dt, 1e-3)
        self.prev_cmd_v = v_next
        return v_next


def create_controller(controller_type: str, **kwargs) -> BaseAdaptiveController:
    key = controller_type.strip().lower()
    if key == 'ffp':
        return FFPController(**kwargs)
    if key == 'fuzzy':
        return FuzzyController(**kwargs)
    if key == 'sfm':
        return SFMController(**kwargs)
    if key == 'mpc':
        return MPCController(**kwargs)
    raise ValueError(f"Unknown controller_type '{controller_type}'. Expected: ffp, fuzzy, sfm, mpc.")
