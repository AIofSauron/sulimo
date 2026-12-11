"""
eskf15_native.py -- eskf15.ESKF15 on the C++ core (native/eskf, module _eskf15_native).

    ESKF15_NATIVE=1   eskf15.ESKF15 is the class built here; eskf15.ESKF15Py stays the
                      Python reference. Default 0: this file is not even imported.
    native/build.sh eskf   builds flight_client/_eskf15_native<EXT_SUFFIX>.so for the
                      Python that runs it (the boards build their own; no internet needed).

WHAT IS C++ AND WHAT IS NOT
    C++ (eskf15_core.cpp): the state, predict (transition matrix, covariance, the
    strapdown step, the rest detector, the rewind buffer), _correct (gates, Joseph form,
    injection, reset), the landmark / gate-normal / pad updates, landmark_H,
    _along_gate_V, joint_landmark_nis, _rewind_begin/_rewind_end with every re-applied
    change (the anchor write-back, the arm-time bias-z inflation, pad and level_fc updates).
    Python, and the reference's OWN functions (bound from eskf15.ESKF15Py, so they read
    eskf15's module globals at call time exactly as the reference does): apply_at,
    rewind_scope, _record, nis_stats, seed_from_rest, at_rest_residual, set_armed,
    update_at_rest, update_zupt, update_level_fc (its re-applied correction is C++ too),
    mark_reset, update_yaw, update_position,
    update_velocity(_along), the drag / model fusion, euler, launch_state, the
    collision / coast inflations, cov_is_healthy, sigma, state, pos_cov. The
    UpdateResult log is the reference's (same class, same objects, same _nis_acc).

CONFIGURATION
    The eskf15 module stays the single source of truth. What the C++ paths read (DT_MAX,
    AB_SANITY, REST_*, REWIND_BUF_S, SIGMA_ZUPT/LVL/GB, SIGMA_AB0, CHI2_95/999) is copied
    from its globals at construction and at every reset() (the reference reads them at
    call time: a global changed after construction needs a reset()). The instance
    sigmas, ACCEL_SCALE, GYRO_SCALE, G_NED are set by reset()/__init__ as the reference
    sets them. Every other knob is read at call time by the Python half. No knob
    branch is refused.

ARRAYS
    e.p, e.v, e.q, e.ab, e.wb, e.P, e.accel_scale, e.gyro_scale, e.g_ned, e.w_body,
    e.a_body, e.last_a_world are numpy views of the filter's buffers, copy-on-write:
    writing into one (`e.P[0:3, :] = 0`) writes the filter, as on the reference's
    array; one held across an update keeps its values, as the reference's does when
    the update rebinds the attribute. Assigning (`e.p = x`) copies x in.
    Differences, none used by any caller: `e.P is e.P` is False; `_buf` is a read-only
    view of the rewind buffer (entries rebuilt as dicts; `e._buf = []` clears it);
    `gyro_map` is copied at assignment (the reference keeps the object); copy.copy and
    copy.deepcopy work, pickle does not.

NUMERICS
    Bit-identical to the reference on numpy linked to the reference BLAS/LAPACK
    (Ubuntu's numpy 1.21.5: `python3 -s` here); to rounding against
    OpenBLAS (pip numpy 2.x). See native/eskf/eskf15_core.hpp.
"""
import contextlib
import copy
import math

import numpy as np

try:
    from _eskf15_native import Core
except ImportError as _e:                                   # pragma: no cover
    raise ImportError(
        "the C++ estimator module is not built for this Python: run "
        "native/build.sh eskf (native/build.sh --python PY eskf for another "
        f"interpreter). ({_e})") from _e


def _print_flush(s):
    print(s, flush=True)


class _BufView:
    """Read-only view of the C++ rewind buffer with the reference's `_buf` interface
    (len, [i] -> the entry as the reference's dict, iteration)."""
    __slots__ = ('_e',)

    def __init__(self, e):
        self._e = e

    def __len__(self):
        return self._e._buf_len()

    def __bool__(self):
        return self._e._buf_len() > 0

    def __getitem__(self, i):
        n = self._e._buf_len()
        if isinstance(i, slice):
            return [self._e._buf_entry(j) for j in range(*i.indices(n))]
        i = int(i)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError('rewind buffer index out of range')
        return self._e._buf_entry(i)

    def __iter__(self):
        for j in range(self._e._buf_len()):
            yield self._e._buf_entry(j)


# the C++ map fusion's own ColoredBias ids (native/eskf/map_fusion.cpp): -1 - n its map-error slots, NATIVE_TRACK_ID0 - n its
# partial rows' OU track slots (n the track's first opening); the Python side's own keys get ids from 0 up
NATIVE_TRACK_ID0 = -1000000

def make_native_class(mod):
    """NativeESKF15 for the eskf15 module `mod`: a real subclass of Core and of
    mod.ESKF15Base, in that MRO.

    Until 2026-09-20 this built a class that CLASS-ASSIGNED 32 of the reference's
    unbound functions onto a pybind11 subclass (`state = ref.state`, and so on),
    and its C++ fast paths fell back by calling `ref._method(self, ...)` -- an
    unbound function on a foreign instance. Both are ordinary inheritance now:
    ESKF15Base supplies everything C++ does not define, and a fall-back is
    `super()._method(...)`.

    MRO order matters and is (NativeESKF15, Core, ESKF15Base): Core must win for
    the methods it defines (predict, _propagate_cov, _push_snapshot, _mark_pad,
    landmark_H, _inject, ...), and ESKF15Base supplies the rest. With the bases
    the other way round the Python numerics would shadow the C++ ones.

    Still a factory rather than a module-level class, for two reasons the plan
    called out: the class must be built AFTER eskf15's body has run (it subclasses
    something defined there), and test_default_is_the_reference asserts this module
    is not even imported when ESKF15_NATIVE is unset. A fresh class per call is
    also what lets importlib.reload(eskf15) rebind cleanly.

    No metaclass conflict: Core's metaclass is pybind11_type, a subclass of type,
    and ESKF15Base is a plain class. That is exactly why the Estimator ABC sits
    ABOVE this in aigp/estimate and not on this chain.
    """
    base = mod.ESKF15Base
    NX = mod.NX

    def UpdateResult(*a):          # the module's class at call time, as the reference looks it up
        return mod.UpdateResult(*a)

    class NativeESKF15(Core, base):
        __doc__ = base.__doc__
        BACKEND = "native"

        # ------------------------------------------------------------ setup --
        def __init__(self, spawn_yaw=math.pi, integration='midpoint',
                     second_order_pos_jacobian=True):
            Core.__init__(self)
            self._set_hooks(mod._envf, _print_flush)
            self.integration = integration
            self.second_order_pos_jacobian = bool(second_order_pos_jacobian)
            self.spawn_yaw = float(spawn_yaw)
            self.gyro_map = np.eye(3)
            self.mount_mode = mod.MOUNT_MODE
            self.gyro_scale = mod.GYRO_SCALE.copy()
            self.reset()

        def __deepcopy__(self, memo):
            new = type(self).__new__(type(self))
            Core.__init__(new)
            new._copy_from(self)
            memo[id(self)] = new
            for k, x in self.__dict__.items():
                new.__dict__[k] = copy.deepcopy(x, memo)
            return new

        def __copy__(self):
            new = type(self).__new__(type(self))
            Core.__init__(new)
            new._copy_from(self)
            new.__dict__.update(self.__dict__)
            return new

        def _configure(self):
            self._set_config(dict(
                DT_MAX=mod.DT_MAX, AB_SANITY=mod.AB_SANITY, REST_W=mod.REST_W,
                REST_A=mod.REST_A, REST_HOLD_S=mod.REST_HOLD_S,
                REWIND_BUF_S=mod.REWIND_BUF_S, SIGMA_ZUPT=mod.SIGMA_ZUPT,
                SIGMA_LVL=mod.SIGMA_LVL, SIGMA_GB=mod.SIGMA_GB, SIGMA_AB0=mod.SIGMA_AB0,
                CHI2_95={int(k): float(v) for k, v in mod.CHI2_95.items()},
                CHI2_999={int(k): float(v) for k, v in mod.CHI2_999.items()}))

        def reset(self, p=None, v=None, q=None):
            """Re-anchor. Default: spawn on the pad -- p=0, v=0, level, yaw=spawn_yaw.
            Also re-reads the module globals the C++ paths use."""
            self._configure()
            P0 = np.diag(np.array([
                mod.SIGMA_P0, mod.SIGMA_P0, mod.SIGMA_P0,
                mod.SIGMA_V0, mod.SIGMA_V0, mod.SIGMA_V0,
                mod.SIGMA_RP0, mod.SIGMA_RP0, mod.SIGMA_Y0,
                mod.SIGMA_AB0, mod.SIGMA_AB0, mod.SIGMA_AB0,
                mod.SIGMA_WB0, mod.SIGMA_WB0, mod.SIGMA_WB0]) ** 2)
            self._reset_core(
                np.zeros(3) if p is None else np.asarray(p, float).copy(),
                np.zeros(3) if v is None else np.asarray(v, float).copy(),
                (mod.euler_to_quat(0.0, 0.0, self.spawn_yaw) if q is None
                 else mod.quat_normalize(np.asarray(q, float).copy())),
                P0)
            self.sigma_a = mod.SIGMA_A
            self.sigma_w = mod.SIGMA_W
            self.sigma_aw = mod.SIGMA_AW
            self.sigma_ww = mod.SIGMA_WW
            self.sigma_prw = mod.SIGMA_PRW
            self.sigma_prw_z_scale = mod.SIGMA_PRW_Z_SCALE
            self.sigma_aw_z_scale = mod.SIGMA_AW_Z_SCALE
            self.sigma_ab0_z_scale = mod.SIGMA_AB0_Z_SCALE
            self.accel_scale = mod.ACCEL_SCALE.copy()
            self._rw_scope = None
            self._t_reset_us = None
            self.n_stale = 0
            self.updates = []
            self._nis_acc = {}
            self.last_update = None
            self.g_ned = mod.G_NED.copy()
            self.g_seed = None
            self._cb_clear_c()      # ColoredBias: kept on once enabled, its slots emptied (as the reference's reset)

        # ------------------------------------------- ColoredBias (gsc-corrfus) --
        # The states and their numerics (decay in predict, the augmented Joseph update, snapshots and the rewind) are
        # in the core; the slot bookkeeping (prune / add / LRU) stays the reference's, run on a ColoredBias read out
        # of the core and written back. Track keys (any hashable) <-> the core's integer ids: a per-filter table.
        def _cb_ids(self):
            d = self.__dict__
            if '_cb_id_of' not in d:
                d['_cb_id_of'], d['_cb_key_of'] = {}, []
            return d['_cb_id_of'], d['_cb_key_of']

        @property
        def cb(self):
            o = self.__dict__.get('_cb_override')
            if o is not None:
                return o
            st = self._cb_state_c()
            if st is None:
                return None
            tau, max_slots, drop_tau, consider, keys, last, u, X, B, konst = st
            c = mod.ColoredBias(tau, max_slots, drop_tau, consider)
            _, key_of = self._cb_ids()
            # a negative id is a slot the C++ map fusion admitted itself: ("map", "native", n) its map states (gsc-fbgate),
            # ("track", "native", n) its partial rows' OU tracks (ids from NATIVE_TRACK_ID0 down; map_fusion.cpp row_bias)
            c.keys = [key_of[i] if i >= 0 else ("map", "native", -1 - i) if i > NATIVE_TRACK_ID0
                      else ("track", "native", NATIVE_TRACK_ID0 - i) for i in keys]
            c.last_us = list(last)
            c.const = [bool(x) for x in konst]
            c.u, c.X, c.B = np.array(u, float), np.array(X, float), np.array(B, float)
            return c

        @cb.setter
        def cb(self, c):
            if c is None:
                raise NotImplementedError("the native colored-bias states cannot be turned off (reset() empties them)")
            st = self._cb_state_c()
            if st is None or tuple(st[:4]) != (c.tau, c.max_slots, c.drop_tau, c.consider):
                raise ValueError("native cb: enable_colored_bias first, with the same settings")
            id_of, key_of = self._cb_ids()
            ids = []
            for k in c.keys:
                if isinstance(k, tuple) and len(k) == 3 and k[:2] == ("map", "native"):
                    ids.append(-1 - int(k[2]))
                    continue
                if isinstance(k, tuple) and len(k) == 3 and k[:2] == ("track", "native"):
                    ids.append(NATIVE_TRACK_ID0 - int(k[2]))
                    continue
                if k not in id_of:
                    id_of[k] = len(key_of)
                    key_of.append(k)
                ids.append(id_of[k])
            self._cb_set_c(ids, [None if t is None else int(t) for t in c.last_us],
                           np.asarray(c.u, float), np.asarray(c.X, float).reshape(NX, -1),
                           np.asarray(c.B, float).reshape(3 * len(ids), 3 * len(ids)),
                           [bool(x) for x in c.const])

        def enable_colored_bias(self, tau_s, max_slots=4, drop_tau=5.0, consider=False):
            st = self._cb_state_c()
            want = (float(tau_s), int(max_slots), float(drop_tau), bool(consider))
            if st is not None:
                if tuple(st[:4]) != want:
                    raise ValueError("enable_colored_bias: already on with other settings")
                return self.cb
            if not want[0] > 0.0:
                raise ValueError("ColoredBias: tau_s > 0")
            self._cb_enable_c(*want)
            return self.cb

        def _cb_admit(self, key, const=False):
            c = self.cb
            self.__dict__['_cb_override'] = c
            try:
                base._cb_admit(self, key, const=const)
            finally:
                self.__dict__['_cb_override'] = None
            self.cb = c

        def _cb_zero_rows(self, rows):
            self._cb_zero_rows_c([int(i) for i in rows])

        def _ref_correct(self, *a, **kw):
            """The reference's _correct on this state; with bias slots in use, on a ColoredBias read out and written back."""
            c = self.cb
            if c is None or not c.m:
                return super()._correct(*a, **kw)
            self.__dict__['_cb_override'] = c
            try:
                res = super()._correct(*a, **kw)
            finally:
                self.__dict__['_cb_override'] = None
            self.cb = c
            return res

        # ------------------------------------------------------- attributes --
        @property
        def integration(self):
            return self._integration

        @integration.setter
        def integration(self, value):
            self._integration = value
            self._set_euler(isinstance(value, str) and value == 'euler')

        @property
        def gyro_map(self):
            return self._gyro_map

        @gyro_map.setter
        def gyro_map(self, M):
            self._gyro_map = M
            self._gyro_map_is_eye = bool(M is None or np.allclose(M, np.eye(3)))
            self._set_gyro_map(np.eye(3) if M is None else np.asarray(M, float),
                               self._gyro_map_is_eye)

        @property
        def _buf(self):
            return _BufView(self)

        @_buf.setter
        def _buf(self, value):
            if len(value):
                raise NotImplementedError('the native rewind buffer can only be cleared (e._buf = [])')
            self._buf_clear()

        # ------------------------------------------------------ rewind glue --
        def _rewind_begin(self, cap_us):
            if cap_us is None or self._buf_len() < 2:
                return None
            return self._rewind_begin_c(int(cap_us))

        def _rewind_end(self, tail):
            for t in self._rewind_end_c(tail):
                self._record(UpdateResult(*t))

        # ----------------------------------------------------------- updates --
        def _correct(self, H, r, V, name, dof, gate=True, allow_rewind_flag=0.0,
                     att_gain_scale=1.0, bias_gain_scale=1.0, consider=None, Hu=None):
            kw = {} if Hu is None else dict(Hu=Hu)
            if consider is not None:
                # a Schmidt-consider gain (eskf_partial round 3, MapFusion(alias_consider=True)): the C++ core has
                # no such argument, so the reference corrects this state (the same fall-back as odd shapes)
                return self._ref_correct(H, r, V, name, dof, gate, allow_rewind_flag,
                                         att_gain_scale, bias_gain_scale, consider=consider, **kw)
            H = np.atleast_2d(np.asarray(H, float))
            r = np.asarray(r, float).reshape(-1)
            V = np.atleast_2d(np.asarray(V, float))
            m = r.shape[0]
            if m == 0 or H.shape != (m, NX) or V.shape != (m, m):
                # anything but the canonical shapes: the reference itself, on this state
                return self._ref_correct(H, r, V, name, dof, gate, allow_rewind_flag,
                                         att_gain_scale, bias_gain_scale, **kw)
            if Hu is not None:
                # the ColoredBias states' map of this measurement (gsc-corrfus): the core's augmented update
                return self._record(UpdateResult(*self._correct_hu_c(
                    H, r, V, np.atleast_2d(np.asarray(Hu, float)), name, int(dof), bool(gate),
                    float(att_gain_scale), float(bias_gain_scale))))
            return self._record(UpdateResult(*self._correct_c(
                H, r, V, name, int(dof), bool(gate), float(att_gain_scale),
                float(bias_gain_scale))))

        def _apply_rest(self, a_m, w_m):
            for t in self._apply_rest_c(a_m, w_m):
                self._record(UpdateResult(*t))

        def _apply_zupt(self, s):
            for t in self._apply_zupt_c(float(s)):
                self._record(UpdateResult(*t))

        def _along_gate_V(self, H, r, V, pos_body):
            H = np.atleast_2d(np.asarray(H, float))
            V = np.atleast_2d(np.asarray(V, float))
            pb = np.asarray(pos_body, float)
            if H.shape != (3, NX) or V.shape != (3, 3) or pb.shape != (3,) or np.size(r) != 3:
                return super()._along_gate_V(H, r, V, pos_body)
            return self._along_gate_V_c(H, np.asarray(r, float), V, pb,
                                        float(mod.R5_ALONG_GATE_CHI2))

        def update_landmark_body(self, pos_body, p_L, V, cap_us=None,
                                 att_gain_scale=None, bias=None):
            """PRIMARY CORRECTION (spec SS5.4a); eskf15.ESKF15Py.update_landmark_body.
            `pos_body` may be a callable f(eskf) -> (3,), evaluated inside the rewind at
            the capture epoch. bias (gsc-fbgate map states): as the reference's."""
            if not callable(pos_body):
                pos_body = np.asarray(pos_body, float)
            ags = mod.LM_ATT_COUPLE if att_gain_scale is None else float(att_gain_scale)
            if bias is not None and self.cb is None:
                raise RuntimeError("update_landmark_body(bias=...): enable_colored_bias first")

            def _do():
                pb = np.asarray(pos_body(self), float) if callable(pos_body) else pos_body
                pL = np.asarray(p_L, float)
                Vc = np.atleast_2d(np.asarray(V, float))
                if bias is not None:
                    for key, _Hb, const in bias:
                        self._cb_admit(key, const=bool(const))
                    Hu = self._cb_Hu(bias, 3)
                    return self._record(UpdateResult(*self._landmark_do_hu_c(
                        pb, pL, Vc, Hu, float(ags), bool(mod.R5_HONEST_ALONG_GATE), float(mod.R5_ALONG_GATE_CHI2))))
                if pb.shape == (3,) and pL.shape == (3,) and Vc.shape == (3, 3):
                    return self._record(UpdateResult(*self._landmark_do_c(
                        pb, pL, Vc, float(ags), bool(mod.R5_HONEST_ALONG_GATE),
                        float(mod.R5_ALONG_GATE_CHI2))))
                H, h0 = self.landmark_H(p_L)            # the reference's _do, verbatim
                r = pb - h0
                if mod.R5_HONEST_ALONG_GATE:
                    Vc = self._along_gate_V(H, r, Vc, pb)
                return self._correct(H, r, Vc, 'landmark', 3, att_gain_scale=ags)
            return self.apply_at(cap_us, _do)

        def update_normal_body(self, n_b, n_L, sigma, cap_us=None):
            """GATE-NORMAL ATTITUDE ANCHOR (spec SS5.4b); eskf15.ESKF15Py.update_normal_body."""
            n_b = np.asarray(n_b, float)
            n_L = np.asarray(n_L, float)
            nb = float(np.linalg.norm(n_b))
            nl = float(np.linalg.norm(n_L))
            if nb < 1e-9 or nl < 1e-9:
                return self._record(UpdateResult('normal', False, None, 3))
            n_b = n_b / nb
            n_L = n_L / nl

            def _do():
                if n_b.shape == (3,) and n_L.shape == (3,):
                    return self._record(UpdateResult(*self._normal_do_c(n_b, n_L, float(sigma))))
                Rm = mod.quat_to_rot(self.q)            # the reference's _do, verbatim
                h0 = Rm.T @ n_L
                d = float(n_b @ h0)
                if abs(d) < 0.5:
                    return self._record(UpdateResult('normal', False, None, 3))
                y = n_b if d > 0.0 else -n_b
                H = np.zeros((3, NX))
                H[:, mod.ITH] = mod.skew(h0)
                Vn = np.eye(3) * float(sigma) ** 2
                return self._correct(H, y - h0, Vn, 'normal', 3)
            return self.apply_at(cap_us, _do)

        def joint_landmark_nis(self, items):
            """RELOC piece B (JCBB kernel); eskf15.ESKF15Py.joint_landmark_nis."""
            if not items:
                return 0.0, 0
            pbs, pLs, Vs = [], [], []
            for pos_body, p_L, V in items:
                pb = np.asarray(pos_body, float)
                pL = np.asarray(p_L, float)
                Va = np.atleast_2d(np.asarray(V, float))
                if pb.shape != (3,) or pL.shape != (3,) or Va.shape != (3, 3):
                    return super().joint_landmark_nis(items)
                pbs.append(pb)
                pLs.append(pL)
                Vs.append(Va)
            return self._joint_nis_c(pbs, pLs, Vs)

    NativeESKF15.__module__ = mod.__name__
    NativeESKF15.__qualname__ = 'NativeESKF15'
    NativeESKF15.__name__ = 'NativeESKF15'
    NativeESKF15.NATIVE = True
    return NativeESKF15


def make_full_class(mod, native_cls):
    """FullNativeESKF15: `native_cls` (the class that flew, make_native_class) with the
    orchestration it kept in Python moved into C++ too -- stage 2a of the C++ port
    (docs/architecture/cpp-port-and-ros2.md; native/eskf/eskf15_orch.cpp). ESKF15_NATIVE_FULL.

    In C++ now: rewind_scope and apply_at (one scope state for C++ and Python callers), the
    stale drop and n_stale, mark_reset, reanchor, euler, yaw_H, update_yaw, update_level_fc,
    update_at_rest, update_zupt, set_armed, seed_from_rest, at_rest_residual, and
    update_landmark_body / update_normal_body for array arguments. A callable pos_body
    (gate_hold's partial fit, evaluated inside the rewind) and odd shapes still take the
    flown class's path, through this apply_at. The attributes those methods keep
    (_t_reset_us, n_stale, g_seed, _last_lvl_us, spawn_yaw, _rw_scope) live in C++.

    Not kept: the Python update log (`updates`, `_nis_acc`, `last_update`) for the updates
    made in C++. Nothing in flight reads it.

    The module globals the C++ reads (VIS_CAP_BATCH, G_FROM_SEED, G_SEED_TOL, the level_fc
    sigma and rate, LM_ATT_COUPLE, the R5 along-gate pair, G_NED) are taken at every
    reset(), as the core's own configuration is; the reference reads them at call time.
    """
    def UR(t):
        return mod.UpdateResult(*t)

    class FullNativeESKF15(native_cls):
        __doc__ = native_cls.__doc__
        BACKEND = "native-full"
        FULL = True

        def _configure(self):
            super()._configure()
            self._f_set_orch_config(dict(
                CAPTS_BATCH=bool(mod.CAPTS_BATCH), G_FROM_SEED=bool(mod.G_FROM_SEED),
                G_SEED_TOL=float(mod.G_SEED_TOL), LEVEL_FC_MIN_DT=float(mod.LEVEL_FC_MIN_DT),
                LEVEL_FC_SIGMA_DEG=float(mod.LEVEL_FC_SIGMA_DEG), LM_ATT_COUPLE=float(mod.LM_ATT_COUPLE),
                LEVEL_FC_IN_FLIGHT=bool(mod.LEVEL_FC_IN_FLIGHT),
                R5_HONEST_ALONG_GATE=bool(mod.R5_HONEST_ALONG_GATE),
                R5_ALONG_GATE_CHI2=float(mod.R5_ALONG_GATE_CHI2), G_NED=mod.G_NED))

        # ------------------------------------------- the attributes, in C++ --
        spawn_yaw = property(lambda s: s._f_spawn_yaw, lambda s, v: setattr(s, "_f_spawn_yaw", float(v)))
        _t_reset_us = property(lambda s: s._f_t_reset_us, lambda s, v: setattr(s, "_f_t_reset_us", v))
        _last_lvl_us = property(lambda s: s._f_last_lvl_us, lambda s, v: setattr(s, "_f_last_lvl_us", v))
        n_stale = property(lambda s: s._f_n_stale, lambda s, v: setattr(s, "_f_n_stale", int(v)))
        g_seed = property(lambda s: s._f_g_seed, lambda s, v: setattr(s, "_f_g_seed", v))

        @property
        def _rw_scope(self):
            return {"open": True} if self._f_scope_open() else None

        @_rw_scope.setter
        def _rw_scope(self, value):
            if value is not None:
                raise NotImplementedError("the C++ scope is opened by rewind_scope only")
            self._f_scope_close()

        # ------------------------------------------------------ the rewind --
        def _stale(self, cap_us):
            return self._f_is_stale(cap_us)

        def is_stale(self, cap_us):
            return self._f_is_stale(cap_us)

        @contextlib.contextmanager
        def rewind_scope(self, cap_us):
            """eskf15.ESKF15Base.rewind_scope, the scope held in C++."""
            k = self._f_scope_begin(cap_us)
            if k == 0:
                yield False
                return
            try:
                yield k == 1
            finally:
                self._f_scope_end()

        def apply_at(self, cap_us, fn):
            """eskf15.ESKF15Base.apply_at around a Python fn, the rewind in C++."""
            mode = self._f_apply_begin(cap_us)
            if mode in (0, 2):
                return mod.UpdateResult('stale', False, None, 0, rewound_ms=float('nan'))
            if mode == 1:
                r = fn()
                ms = self._f_apply_scope_ms(cap_us)
                if isinstance(r, mod.UpdateResult):
                    r.rewound_ms = ms
                return r
            if mode == 3:
                r = fn()
                if isinstance(r, mod.UpdateResult) and cap_us is not None and self._buf_len() >= 2:
                    r.rewound_ms = float('nan')
                return r
            try:
                r = fn()
            finally:
                ms = self._f_apply_end()
            if isinstance(r, mod.UpdateResult):
                r.rewound_ms = ms
            return r

        def mark_reset(self):
            self._f_mark_reset()

        def reanchor(self, p=None, v=None, q=None, sigma_p=None, sigma_v=None, sigma_yaw=None, why=""):
            self._f_reanchor(p, v, q, sigma_p, sigma_v, sigma_yaw)

        # ------------------------------------------------------ the updates --
        def euler(self):
            return self._f_euler()

        def yaw_H(self):
            return self._f_yaw_H()

        def update_yaw(self, psi_meas, sigma, cap_us=None):
            return UR(self._f_update_yaw(float(psi_meas), float(sigma), cap_us))

        def update_level_fc(self, roll, pitch, sigma=None, cap_us=None):
            t = self._f_update_level_fc(float(roll), float(pitch), sigma, cap_us)
            return None if t is None else UR(t)

        def update_at_rest(self, a_m, w_m, throttle=None):
            return self._f_update_at_rest(a_m, w_m, throttle)

        def update_zupt(self, sigma=None):
            return self._f_update_zupt(sigma)

        def set_armed(self, armed=True):
            self._f_set_armed(bool(armed))

        def seed_from_rest(self, a_m, w_samples=None, yaw=None):
            self._f_seed_from_rest(a_m, w_samples, yaw)
            return self

        def at_rest_residual(self, a_m):
            return self._f_at_rest_residual(a_m)

        def update_landmark_body(self, pos_body, p_L, V, cap_us=None, att_gain_scale=None, bias=None):
            if not callable(pos_body):
                pb = np.asarray(pos_body, float)
                pL = np.asarray(p_L, float)
                Vc = np.atleast_2d(np.asarray(V, float))
                if pb.shape == (3,) and pL.shape == (3,) and Vc.shape == (3, 3):
                    if bias is None:
                        return UR(self._f_update_landmark_body(pb, pL, Vc, cap_us, att_gain_scale))
                    # gsc-fbgate map states: the slots admitted by the core inside its rewind; keys -> the core's ids
                    if self.cb is None:
                        raise RuntimeError("update_landmark_body(bias=...): enable_colored_bias first")
                    id_of, key_of = self._cb_ids()
                    ids = []
                    for key, _Hb, _c in bias:
                        if isinstance(key, tuple) and len(key) == 3 and key[:2] == ("map", "native"):
                            ids.append(-1 - int(key[2]))
                            continue
                        if key not in id_of:
                            id_of[key] = len(key_of)
                            key_of.append(key)
                        ids.append(id_of[key])
                    return UR(self._f_update_landmark_body_bias(
                        pb, pL, Vc, cap_us, att_gain_scale, ids, [bool(c) for _k, _h, c in bias],
                        [np.asarray(h, float) for _k, h, _c in bias]))
            return super().update_landmark_body(pos_body, p_L, V, cap_us=cap_us, att_gain_scale=att_gain_scale, bias=bias)

        def update_normal_body(self, n_b, n_L, sigma, cap_us=None):
            nb = np.asarray(n_b, float)
            nL = np.asarray(n_L, float)
            if nb.shape == (3,) and nL.shape == (3,):
                return UR(self._f_update_normal_body(nb, nL, float(sigma), cap_us))
            return super().update_normal_body(n_b, n_L, sigma, cap_us=cap_us)

    FullNativeESKF15.__module__ = mod.__name__
    FullNativeESKF15.__qualname__ = 'FullNativeESKF15'
    FullNativeESKF15.__name__ = 'FullNativeESKF15'
    FullNativeESKF15.NATIVE = True
    return FullNativeESKF15
