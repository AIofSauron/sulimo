"""
eskf15.py -- 15-state error-state Kalman filter (Sola 2017, arXiv:1711.02508).

WHAT THIS IS
    A literature-faithful aided-INS ESKF, implemented per the specification in
    the design notes:

      * Sola (2017) "Quaternion kinematics for the error-state Kalman filter"
        SS5.3-5.4 (true/nominal/error kinematics, discrete propagation),
        SS6.1-6.3 (correction / injection / reset), App. C (integration order),
        App. E.2 (noise-impulse construction).
      * Foehn et al., "AlphaPilot: Autonomous Drone Racing", Auton. Robots 46,
        307-320 (2022), SSV -- the known-gate-map racing instantiation.

    Nominal state (18 scalars, 16 DOF stored):
        x   = [ p(3), v(3), q(4), a_b(3), w_b(3) ]     p,v world NED; q body->world
    Error state (15):
        dx  = [ dp(3), dv(3), dtheta(3), da_b(3), dw_b(3) ]
        q_t = q (x) q{dtheta}          LOCAL (body) error, HAMILTON convention

    Hamilton quaternion order (w,x,y,z), matching Sola AND this repo's
    `ekf.quat_*` helpers, which are imported rather than re-implemented so the
    two can never disagree. This is NOT the JPL convention of Trawny &
    Roumeliotis (TR 2005-002) -- do not mix the two.

    Gravity g = [0,0,+|g|] NED is a CONSTANT, not a state (spec SS4.3): we start
    at rest on a pad at a known yaw, so q0 is known and the 3 gravity states and
    their linearisation subtlety are not needed. Its MAGNITUDE is taken from the
    at-rest seed sample (seed_from_rest), because the accelerometer's absolute
    scale is only known to ~0.2 % and drifts with temperature (METHOD 4.2): a
    fixed 9.81 against a sensor that reads 9.79 at rest is a permanent 0.02 m/s^2
    of free fall, 140 m of vertical drift in 167 s of IMU-only propagation.
    ESKF15_G_FROM_SEED=0 keeps the fixed 9.81.

MEASURED DEVIATIONS FROM THE SPEC
    IMU RATE. The spec assumed ~60 Hz. The wire actually carries 112-128 Hz
    with 27-38% DUPLICATE `time_usec`; distinct sim stamps arrive at ~78-82 Hz.
    Duplicates need no special handling -- they arrive as dt <= 0 and the dt
    guard rejects them. (A 60 Hz reading is a sampling artefact of any log
    that snapshots once per control tick -- replaying such a log integrates a
    decimated gyro.)

    GYRO SIGN. `gyro_sign = [-1, -1, -1]` -- the z axis flips. Settled by four
    independent lines of evidence across three laps plus a reproduction here on
    a frame-proof metric. This module does not bake it in: `ekf.ESKF` composes
    whatever map is needed to reach GYRO_SIGN_TARGET (below) from the current
    `ekf.gyro_sign`, so the composition collapses to the identity if the source
    ever changes. Dependencies are listed under "WHERE THE GYRO SIGN MATTERS".

    GYRO SCALE is NOT warranted. There is no measured roll-rate-proportional
    error (0.68-0.93 deg against a correctly-framed comparand). The
    `gyro_scale` parameter survives only as a default-inert hook.

    R_mount IN THE GYRO PATH is a frame CONVENTION, not an accuracy choice,
    provided both inertial inputs are mapped identically -- scored each in its
    own frame the two modes are the same estimator to 0.001 deg. What costs
    ~10 deg is mixing them: scoring a mount-applied estimate against an
    airframe-frame comparand, or vice versa.

FRAME CONTRACT (spec SS5.0, RULE F1 -- the "two-frames trap")
    This class's body frame `B` is *the IMU frame pre-rotated by R_mount*. Both
    inertial inputs must be mapped IDENTICALLY before they are handed in:

        a_m^B = R_mount @ a_raw
        w_m^B = R_mount @ (gyro_sign * w_raw)

    `ESKF15.predict()` therefore takes the ALREADY-MAPPED body-frame specific
    force and body rate. The mapping itself stays where it already lives and is
    LOCKED -- `ekf.ESKF.predict` (gyro_sign = [-1,-1,1], R_mount from the at-rest
    calibration, the yaw-hand stage). Keeping exactly one copy of that chain is
    what makes RULE F1 true by construction instead of by review.

    Consequence: `self.q` estimates R_est = R_af . R_mount^T (the *estimator
    frame* attitude), so any external comparand must be in that same frame
    (the `*_e` convention, spec RULE F2). The `*_c` convention is a
    scalar-euler approximation of the OLD stack and carries a roll-dependent
    pitch bias.

WHAT IS DELIBERATELY NOT HERE
    No thrust model, no drag constant, no MODEL_BIAS, no AccelBiasKF, no slew
    followers, no hand-scheduled trust modulation, no VMAX clamp. The
    accelerometer is the INPUT (Sola SS5.3); the only state that can absorb a
    constant specific-force error is `a_b`, and it moves ONLY through a
    covariance-weighted Kalman gain bounded by its own Q (spec SS5.6.4). There is
    no hand-gained residual feedback path anywhere in this file -- that is the
    structural difference from the live-falsified MODEL_BIAS attempt, together
    with `a_b` being BODY-frame (so vehicle rotation re-projects it; course 2's
    540 deg of yaw is the excitation that makes it observable) rather than
    yaw-carried.

WHERE THE GYRO SIGN MATTERS (correction C3 -- every dependency, so a flip can be
audited rather than hunted):

  1. `ESKF15.gyro_map` (below) -- the ONLY knob inside this module. Default I.
  2. `ekf.ESKF.predict`'s locked chain `R_mount @ (gyro_sign * w_raw)` -- where
     the sign ACTUALLY lives today, plus the `yaw_hand` reflection stage. This
     module never sees the raw gyro, so it inherits whatever that chain decides.
  3. `ESKF15.yaw_H` -- the sign of `d psi / d dtheta_z`. A z flip flips the sense
     of every yaw correction, so a yaw measurement would drive the state the
     WRONG WAY if the sensing sign and the measurement convention disagree.
  4. `update_normal_body` / `update_landmark_body` -- both are sign-agnostic in
     themselves (they measure `R^T x`), but they inherit (2) through `q`.
  5. The spawn yaw datum (`ekf.SPAWN_YAW`) -- an initial condition, unaffected
     by a rate sign, but it is what a yaw error is measured against.

  >>> IF THE VERDICT IS A FLIP, DO NOT APPLY IT HERE. <<< Apply it in the locked
  chain (`ekf.gyro_sign` / the `yaw_hand` stage) AND mirror it in
  `r1_controller._invert_rates`, so sensing and command stay EXACT INVERSES.
  Flipping only the estimator gives a coherent-looking closed loop with a
  mirrored absolute attitude -- which is precisely the 2026-07-16 defect
  (`gyro_sign=[-1,1,1]`, det -1) that corrupted every absolute consumer while
  the loop looked healthy. `ESKF15.gyro_map` exists so the flip can be BENCHED
  offline (with the gyro z sign flipped) before it is committed to
  the locked chain -- it is a measurement instrument, not a ship path.

GYRO SCALE: NOT WARRANTED (correction C2 -- RETRACTED, recorded so it is not
re-derived from the withdrawn number by someone reading an older draft)

  A previous draft of this file argued a gyro scale STATE was warranted, from a
  measurement that has since been withdrawn (see C2 above). With that number
  gone there is no evidence of any rate-proportional attitude error, and the
  correct action is to NOT add states. `gyro_scale` remains only as a
  default-inert parameter.

  The one durable, measurement-independent fact from that work is a structural
  one, and it is kept as a test because it is worth knowing if a real
  multiplicative error is ever found:
      an ADDITIVE `dw_b` state cannot absorb a MULTIPLICATIVE gyro error.
  `test_gyro_scale_is_not_absorbed_by_bias_state` demonstrates it on synthetic
  data. If such an error is ever MEASURED (against the correct attitude form),
  the 18-state promotion is mechanical:
      d(dtheta)/d(dk)   = J_r(dtheta) diag(M w_m - w_b) dt
      d(dtheta)/d(dw_b) = -J_r(dtheta) diag(k) dt      (already implemented)
  plus a random-walk Q term for `k`. Until then: do not build it.

WHAT IT IS NOT VALIDATED FOR (be honest -- see the module test suite)
    Everything checkable WITHOUT a reference is checked in the unit tests:
    numeric Jacobians, covariance symmetry/PD, reset behaviour, reduction to
    known cases, NIS and NEES consistency on synthetic data, integration order.
    Everything here is verified against synthetic data and analytic identities
    only. In-flight behaviour is judged from race telemetry -- gate
    registration and COLLISION events -- not from the estimator's own state.
"""
import contextlib
import math

import numpy as np

import params

# The quaternion/rotation helpers live in one place rather than being
# duplicated: they are the repo's locked convention and a second copy is a
# latent divergence. They were in ekf.py until 2026-09-20, which made this a
# module-level import against ekf.py's deferred import back -- the repo's only
# import cycle. aigp.rotations holds the same bodies and imports nothing local.
from aigp.rotations import (quat_to_rot, quat_normalize, quat_mul, quat_from_rotvec,
                            quat_to_euler, euler_to_quat, skew)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
G_NED = np.array([0.0, 0.0, 9.81])       # gravity, NED (down positive)

# PREDICT HOT PATH (captsperf): np.eye() allocates and fills on every call and
# predict/transition_matrix/_right_jacobian call it ~7x per IMU sample. These
# module constants are READ-ONLY -- every use below either copies first or feeds
# an expression that allocates a new array. Bit-identical by construction
# (np.eye(3) and np.diag(np.ones(3)) are exactly this matrix).
_EYE3 = np.eye(3)
_EYE3.flags.writeable = False

# State-block slices (ordering matches Sola eq. 266 minus the gravity block, so
# his F_x eq. 270 drops in with the last block row/column removed).
IP = slice(0, 3)      # dp
IV = slice(3, 6)      # dv
ITH = slice(6, 9)     # dtheta   (LOCAL/body error)
IAB = slice(9, 12)    # da_b     (BODY frame)
IWB = slice(12, 15)   # dw_b     (BODY frame)
NX = 15

# --------------------------------------------------------------------------- #
# CACHED CONSTANTS. The profile of `predict` is ~97% CPython/numpy dispatch on
# 3x3 operands, not arithmetic: the 15x15 `F @ P @ F.T` costs 2.5 us while
# BUILDING F costs 55 us. `np.eye(3)`/`np.eye(15)`/`np.diag(...)` rebuilt every
# tick are pure waste; these module constants replace them. They are READ-ONLY
# (writeable=False) -- use them as rvalues only.
# --------------------------------------------------------------------------- #
_EYE15 = np.eye(NX)
_EYE15.flags.writeable = False
_DIAG_IDX = np.arange(NX)          # for the P-diagonal noise injection

# chi-square quantiles, dof 1..3 (the only dofs any measurement here uses).
CHI2_95 = {1: 3.841, 2: 5.991, 3: 7.815}
CHI2_999 = {1: 10.828, 2: 13.816, 3: 16.266}
CHI2_99 = {1: 6.635, 2: 9.210, 3: 11.345}     # update_landmark_body_partial's gate (k dof)


def _envf(name, default):
    """The one parameter read at CALL time rather than at import (RELOC_ARM_SIG_V/TH in arm());
    also the hook the C++ core calls for the same two (eskf15_native._set_hooks). The name and
    the signature are the C++'s; `default` is ignored -- params.yaml holds it."""
    return float(params.get(name, live=True))


# R5 FIX 2 flags (see the block above the CHI2 quantiles for the full rationale).
# PROMOTED DEFAULT ON 2026-07-22 (commit d1a0594: with the
# four honest-R vision-fusion flags on, fix_NIS/dof went 3.6x->~1.0 and the
# stack threaded gates 0-11; without them vision-ON regressed below IMU-only).
# Set R5_HONEST_ALONG_GATE=0 for the old byte-identical-off behavior.
R5_HONEST_ALONG_GATE = params.get('R5_HONEST_ALONG_GATE')
R5_ALONG_GATE_CHI2 = params.get('R5_ALONG_GATE_CHI2')   # 1-dof chi2_95


# Densities (per sqrt(Hz)) since 2026-09-17, so Q per second no longer depends on the IMU
# rate: the old per-sample 0.20 m/s^2 and 0.01 rad/s at the wire's 92.3 Hz are these values
# (x sqrt(1/92.3)). Measured against the props-on log in METHOD.md 4.2: sigma_a 6x generous
# in steady flight, sigma_w 5-7x small under aggression. The env vars changed units too.
# Swept on run 0044 with the board-faithful replay (tools/replay, 2026-09-17): x3 and x6
# the wire-equivalent 0.0208 / 0.00104 -- the filter was overconfident (the track
# 24 m below the floor with sigma 1 m; 3 m and lost 7.8 -> 6.2 s at these).
SIGMA_A = params.get('ESKF15_SIGMA_A')      # m/s^2/sqrt(Hz)   accel noise density
SIGMA_W = params.get('ESKF15_SIGMA_W')     # rad/s/sqrt(Hz)   gyro noise density
SIGMA_AW = params.get('ESKF15_SIGMA_AW')     # m/s^2*sqrt(s)  accel-bias walk
SIGMA_WW = params.get('ESKF15_SIGMA_WW')    # rad/s*sqrt(s)  gyro-bias walk

ACCEL_SCALE = np.asarray(params.get('ESKF15_ACCEL_SCALE'), float)   # estimator-body x,y,z

SIGMA_PRW = params.get('ESKF15_SIGMA_PRW')     # m*sqrt(s)  position model-error walk (opt-in; flight-gated)
SIGMA_PRW_Z_SCALE = params.get('ESKF15_SIGMA_PRW_Z_SCALE')  # z-walk multiplier (opt-in)

SIGMA_AW_Z_SCALE = params.get('ESKF15_SIGMA_AW_Z_SCALE')  # accel-bias-z walk multiplier (opt-in)

SIGMA_AB0_Z_SCALE = params.get('ESKF15_SIGMA_AB0_Z_SCALE')  # arm-time bias-z prior multiplier: 0.30 m/s^2 covers
                                                            # the +0.10-0.14 props-on rectification step (METHOD 4.2)

SIGMA_P0 = params.get('ESKF15_SIGMA_P0')       # m      the pilot's placement on the start box (0.05 pinned
                                               #        run 0045's filter 3.7 m from the drone: every gate no_match)
SIGMA_V0 = params.get('ESKF15_SIGMA_V0')      # m/s    at rest
SIGMA_RP0 = math.radians(params.get('ESKF15_SIGMA_RP0_DEG'))
SIGMA_Y0 = math.radians(params.get('ESKF15_SIGMA_Y0_DEG'))   # the placement's heading, likewise
SIGMA_AB0 = params.get('ESKF15_SIGMA_AB0')    # m/s^2
SIGMA_WB0 = params.get('ESKF15_SIGMA_WB0')   # rad/s

AB_SANITY = params.get('ESKF15_AB_SANITY')     # m/s^2 -- LOG AND FLAG, never clamp
DT_MAX = params.get('ESKF15_DT_MAX')          # s -- above this: skip + inflate

# At-rest detection gates (spec SS5.4c).
REST_W = params.get('ESKF15_REST_W')          # rad/s
REST_A = params.get('ESKF15_REST_A')          # m/s^2 off |g|
REST_HOLD_S = params.get('ESKF15_REST_HOLD_S')  # s sustained
# |g| from the at-rest seed: on, and accepted only within G_SEED_TOL of 9.81 so a
# seed taken while moving (or in wrong units) cannot poison the propagation.
G_FROM_SEED = params.get('ESKF15_G_FROM_SEED') > 0.5
G_SEED_TOL = params.get('ESKF15_G_SEED_TOL')  # m/s^2, ~3 %
LEVEL_FC_SIGMA_DEG = params.get('ESKF15_LEVEL_FC_SIGMA_DEG')  # the FC's roll/pitch as a gravity direction, in flight (2.0 until 2026-09-21; 10 flew on Frodo 0192)
LEVEL_FC_MIN_DT = params.get('ESKF15_LEVEL_FC_MIN_DT')      # s: MSP_ATTITUDE at 20 Hz, fused at <= 10 Hz (its error is coloured)
LEVEL_FC_IN_FLIGHT = params.get('ESKF15_LEVEL_FC_IN_FLIGHT')  # 0: not fused once armed -- the C++ orchestration's (eskf15_orch.cpp)
SIGMA_ZUPT = params.get('ESKF15_SIGMA_ZUPT')   # m/s
SIGMA_LVL = params.get('ESKF15_SIGMA_LVL')     # m/s^2
SIGMA_GB = params.get('ESKF15_SIGMA_GB')      # rad/s

REWIND_BUF_S = params.get('ESKF15_REWIND_S')    # s of IMU+snapshot history

# CAPTS BATCH: fold every measurement that shares one
# camera frame's capture epoch into ONE rewind+replay (`rewind_scope`) instead
# of one per update. EXACT (see rewind_scope's docstring: M composing rewinds to
# the same epoch and one scope produce bit-identical states) and it REPAIRS the
# same-epoch clobber defect proven by test_capts PART 4. Kill-switch only --
# there is no reason to run with it off except to reproduce the old numbers.
CAPTS_BATCH = params.get('VIS_CAP_BATCH')

# --- C3: THE GYRO SIGN. VERDICT SETTLED 2026-07-21: [-1, -1, -1]. -----------
# Kept as a SINGLE EXPLICIT PARAMETER, not baked in, because the source change
# in the old stack (ekf.gyro_sign, still [-1,-1,+1]) has NOT been made yet.
# ekf.ESKF composes whatever map is needed to reach this target from whatever
# ekf.gyro_sign currently is, so when the source change lands the composed map
# collapses to the identity automatically and CANNOT double-apply.
#
# Evidence (four independent lines x three laps): sensor-level diagonal TLS fit
# z = -0.985/-0.988/-0.993 (rho -0.997); strict open-loop integration 69-78 deg
# yaw RMSE shipping vs 1.6-2.3 deg z-flipped; the live logged integrand (wbz
# correlates -0.60..-0.62 with the commanded yaw rate while wbx is +0.93 with
# the commanded roll rate); and 5 live laps (slopes all negative, median
# -1.044).
# Reproduced independently here on a frame-proof metric (the RELATIVE rotation
# from t0, which cancels any anchoring constant exactly): regr_1 80.5 -> 2.9
# deg, regr_2 83.7 -> 4.7 deg.
GYRO_SIGN_TARGET = np.array([
    params.get('ESKF15_GYRO_SIGN_X'),
    params.get('ESKF15_GYRO_SIGN_Y'),
    params.get('ESKF15_GYRO_SIGN_Z')])

MOUNT_MODE = str(params.get('ESKF15_MOUNT_MODE')).strip().lower()
if MOUNT_MODE not in ('both', 'none'):
    MOUNT_MODE = 'both'

GYRO_SCALE = np.array([params.get('ESKF15_GYRO_SCALE_X'),
                       params.get('ESKF15_GYRO_SCALE_Y'),
                       params.get('ESKF15_GYRO_SCALE_Z')])

LM_ATT_COUPLE = params.get('ESKF_LM_ATT_COUPLE')

DRAG_KY = params.get('DRAG_KY')          # /s  lateral (body-y) drag coefficient
DRAG_KX = params.get('DRAG_KX')            # /s  along-track: 0 = unused (unusable fit)
DRAG_SIG_Y = params.get('DRAG_SIG_Y')     # m/s^2 body-y specific-force meas noise
DRAG_SIG_X = params.get('DRAG_SIG_X')     # m/s^2 body-x meas noise (broad; ~unused)
# The fit residual is 0.10 m/s^2; DRAG_SIG_Y is inflated to 0.14 as an honest
# margin for the tick-to-tick CORRELATED model error (nonlinearity, the quad term,
# unmodeled cross-coupling) that a per-tick white-noise fusion would otherwise
# double-count -- consistent with fusing at the IMU rate (Sola App. E.2: R from
# experimental residuals; PX4 inflates BCOEF noise for the same reason).
DRAG_BIAS_COUPLE = params.get('DRAG_BIAS_COUPLE')  # 0 = decouple accel-bias (safe)
DRAG_ATT_COUPLE = params.get('DRAG_ATT_COUPLE')    # attitude coupling is real+weak
DRAG_MIN_DT = params.get('DRAG_MIN_DT')    # s  min interval between drag fusions (0=every tick)

DRAG_QUADRATIC = params.get('DRAG_QUADRATIC')  # opt-in: quadratic k_eff=k_q*|v_h| drag model
DRAG_KQ = params.get('DRAG_KQ')          # /m  quadratic isotropic drag coeff (system id, pooled 13-flight corpus)
DRAG_QUAD_VMIN = params.get('DRAG_QUAD_VMIN')  # m/s  in-plane speed floor (s<eps -> zero drag rows, avoids 1/s Jacobian blow-up, the design notes SS3.1/SS7.3)

MODEL_FUSE = params.get('MODEL_FUSE')          # opt-in: full v5 3-axis specific-force fusion
MODEL_A0 = params.get('MODEL_A0')  # thrust map c = A0 + A1*thr (V5 ladder)
MODEL_A1 = params.get('MODEL_A1')
MODEL_KQ = params.get('MODEL_KQ')             # /m   V5 quadratic isotropic horizontal drag
MODEL_DZ = params.get('MODEL_DZ')              # /s   V5 linear vertical drag
MODEL_DU_X = params.get('MODEL_DU_X')  # thrust-tilt body-x (map-conditioned)
MODEL_DU_Y = params.get('MODEL_DU_Y')  # thrust-tilt body-y (~0)
MODEL_TAU_A = params.get('MODEL_TAU_A')         # s    actuator lag (throttle->thrust), V4/V5
MODEL_SIG_X = params.get('MODEL_SIG_X')         # m/s^2 body-x residual sigma (V4 char)
MODEL_SIG_Y = params.get('MODEL_SIG_Y')        # m/s^2 body-y residual sigma (V4 char)
MODEL_SIG_Z = params.get('MODEL_SIG_Z')          # m/s^2 body-z residual sigma (raw-IMU vibration floor, V4/V5)
MODEL_FUSE_DT = params.get('MODEL_FUSE_DT')     # s    decimation ~ residual tau (colored-noise honesty)
MODEL_FUSE_Z = params.get('MODEL_FUSE_Z')       # fuse the (weak) vertical axis too
MODEL_ATT_COUPLE = params.get('MODEL_ATT_COUPLE')   # Schmidt-decouple attitude (gyro is the anchor)
MODEL_BIAS_COUPLE = params.get('MODEL_BIAS_COUPLE')  # Schmidt-decouple accel bias (safe, as DRAG_FUSE)


class UpdateResult:
    """Per-update record. Everything a consistency audit needs, nothing more."""
    __slots__ = ('name', 'accepted', 'nis', 'dof', 'inflated', 'dp_norm',
                 'dv_norm', 'dtheta_norm', 'rewound_ms', 'innov')

    def __init__(self, name, accepted, nis, dof, inflated=1.0,
                 dp_norm=0.0, dv_norm=0.0, dtheta_norm=0.0, rewound_ms=0.0,
                 innov=None):
        self.name = name
        self.accepted = bool(accepted)
        self.nis = nis
        self.dof = dof
        self.inflated = float(inflated)
        self.dp_norm = float(dp_norm)
        self.dv_norm = float(dv_norm)
        self.dtheta_norm = float(dtheta_norm)
        self.rewound_ms = float(rewound_ms)
        # RELOC per-fix innovation log: y = z - h(x). Carried out to the gate-id-
        # aware caller (ekf.ESKF) which writes fix_log.csv. None until set.
        self.innov = None if innov is None else np.asarray(innov, float).copy()

    def __repr__(self):
        return (f"<{self.name} acc={self.accepted} nis="
                f"{'nan' if self.nis is None else round(self.nis, 3)}/{self.dof} "
                f"|dp|={self.dp_norm:.3f}>")


class ColoredBias:
    """CORRELATED MEASUREMENT ERROR as augmented states (gsc-corrfus, 2026-10-29; off unless
    ESKF15Base.enable_colored_bias was called -- every code path below is then skipped).

    A measurement source whose errors along one TRACK (the same object seen frame after frame)
    share a slowly varying part is modelled as  z = h(x) + Hb u + w : w white, u a per-track
    3-vector, a unit-variance Ornstein-Uhlenbeck process (first-order Gauss-Markov,
    u(t+dt) = rho u(t) + sqrt(1 - rho^2) xi, rho = exp(-dt / tau), stationary cov I), and Hb the
    measurement's own (k x 3) map of it (the caller scales it). The textbook treatment of coloured
    measurement noise (Bryson & Henrikson 1968; Gelb 1974 sec. 4.6; Bar-Shalom, Li & Kirubarajan
    2001 sec. 8.2): u is ESTIMATED jointly with the 15 error states, so a shared offset is learned
    as an offset (and a drifting one as its drift) instead of being averaged into the position or
    read as a velocity, and N rows of one track carry the information their correlation allows,
    not N rows' worth.

    Exact augmentation, held as blocks next to the 15x15 P so nothing else changes size:
    u (3m), X = cov(dx, u) (15 x 3m), B = cov(u) (3m x 3m), one 3-block ('slot') per track.
    predict: X <- F X rho, B <- rho^2 B + (1 - rho^2) I, u <- rho u. _correct: the Joseph update
    of the full (15 + 3m) covariance. A slot is created at its track's first measurement (u = 0,
    B = I, uncorrelated: the stationary prior) and dropped (exact marginalisation) when its track
    has been silent for drop_tau taus (rho^drop_tau ~ 0.007: its prior again) or when max_slots
    are in use (the least recently used goes). consider=True: a Schmidt consider model (u is never
    corrected; its covariance and cross-covariances are carried, so the update is consistent but
    no offset is learned).

    CONSTANT slots (gsc-corrsig, 2026-10-29; add(const=True), none unless a caller asks): a random
    CONSTANT instead of an OU -- rho = 1 (u, X's columns and B's rows kept as they are, apart from
    F), never dropped for silence, and their own LRU pool of max_slots. The map's error at one
    opening (map_fusion partial_corr_map="bias"): fixed in the world for the whole flight, so it
    has no correlation time to decay over. Without a constant slot every path is the OU one,
    bit for bit."""

    def __init__(self, tau_s, max_slots=4, drop_tau=5.0, consider=False):
        if not tau_s > 0.0:
            raise ValueError("ColoredBias: tau_s > 0")
        self.tau = float(tau_s)
        self.max_slots, self.drop_tau, self.consider = int(max_slots), float(drop_tau), bool(consider)
        self.keys, self.last_us, self.const = [], [], []
        self.u = np.zeros(0)
        self.X = np.zeros((NX, 0))
        self.B = np.zeros((0, 0))

    @property
    def m(self):
        return len(self.keys)

    def copy(self):
        c = ColoredBias.__new__(ColoredBias)
        c.tau, c.max_slots, c.drop_tau, c.consider = self.tau, self.max_slots, self.drop_tau, self.consider
        c.keys, c.last_us, c.const = list(self.keys), list(self.last_us), list(self.const)
        c.u, c.X, c.B = self.u.copy(), self.X.copy(), self.B.copy()
        return c

    def slot(self, key):
        return self.keys.index(key) if key in self.keys else None

    def drop(self, i):
        keep = np.r_[0:3 * i, 3 * i + 3:3 * self.m]
        del self.keys[i]
        del self.last_us[i]
        del self.const[i]
        self.u, self.X, self.B = self.u[keep], self.X[:, keep], self.B[np.ix_(keep, keep)]

    def prune(self, t_us):
        """Drop OU slots silent for drop_tau taus (t_us: now); a constant slot is never forgotten for silence."""
        if t_us is None:
            return
        for i in reversed(range(self.m)):
            if (not self.const[i] and self.last_us[i] is not None
                    and (t_us - self.last_us[i]) * 1e-6 > self.drop_tau * self.tau):
                self.drop(i)

    def add(self, key, t_us, const=False):
        const = bool(const)
        same = [i for i in range(self.m) if self.const[i] == const]      # each kind its own pool of max_slots
        if len(same) >= self.max_slots:
            lru = min(same, key=lambda i: -1 if self.last_us[i] is None else self.last_us[i])
            self.drop(lru)
        m = self.m
        self.keys.append(key)
        self.last_us.append(t_us)
        self.const.append(const)
        self.u = np.concatenate([self.u, np.zeros(3)])
        self.X = np.concatenate([self.X, np.zeros((NX, 3))], axis=1)
        B = np.zeros((3 * m + 3, 3 * m + 3))
        B[:3 * m, :3 * m] = self.B
        B[3 * m:, 3 * m:] = np.eye(3)
        self.B = B
        return m

    def decay(self, dt, F=None):
        """The time update over dt (F: the error-state transition of the same step; None = identity)."""
        if self.m == 0 or not dt > 0.0:
            return
        rho = math.exp(-float(dt) / self.tau)
        if not any(self.const):
            self.X = (self.X if F is None else F @ self.X) * rho
            self.B = rho * rho * self.B + (1.0 - rho * rho) * np.eye(3 * self.m)
            self.B = 0.5 * (self.B + self.B.T)
            self.u = rho * self.u
            return
        # per-slot rho (1 for a constant slot); the C++ core (Core::cb_decay) computes the same products in the same order
        r = np.repeat(np.array([1.0 if c else rho for c in self.const]), 3)
        self.X = (self.X if F is None else F @ self.X) * r
        self.B = np.outer(r, r) * self.B + np.diag(1.0 - r * r)
        self.B = 0.5 * (self.B + self.B.T)
        self.u = r * self.u

    def Hfull(self, key, Hb):
        """(k x 3m) measurement map of the whole bias vector for a measurement of track `key` (zeros if it has no slot)."""
        Hb = np.atleast_2d(np.asarray(Hb, float))
        H = np.zeros((Hb.shape[0], 3 * self.m))
        i = self.slot(key)
        if i is not None:
            H[:, 3 * i:3 * i + 3] = Hb
        return H


class ESKF15Base:
    """15-state error-state Kalman filter. See module docstring for the frame
    contract: `predict()` takes MOUNT-APPLIED body-frame IMU inputs."""

    cb = None          # ColoredBias states (gsc-corrfus): None = off (the C++ classes: a property over the core's states)

    # ---------------------------------------------------------------- setup --
    def __init__(self, spawn_yaw=math.pi, integration='midpoint',
                 second_order_pos_jacobian=True):
        self.integration = integration
        self.second_order_pos_jacobian = bool(second_order_pos_jacobian)
        self.spawn_yaw = float(spawn_yaw)
        # correction C3: THE single gyro sign/frame parameter of this module.
        # Identity by default -- the sign lives in the locked upstream chain.
        # Kept as a full 3x3 (not a sign vector) so a frame verdict, not just a
        # sign verdict, can be benched without touching anything else.
        self.gyro_map = np.eye(3)      # property: caches the identity verdict
        self.mount_mode = MOUNT_MODE
        # correction C2: static gyro scale correction. See the module docstring.
        self.gyro_scale = GYRO_SCALE.copy()
        self.reset()

    def reset(self, p=None, v=None, q=None):
        """Re-anchor. Default: spawn on the pad -- p=0, v=0, level, yaw=spawn_yaw."""
        self.p = np.zeros(3) if p is None else np.asarray(p, float).copy()
        self.v = np.zeros(3) if v is None else np.asarray(v, float).copy()
        self.q = (euler_to_quat(0.0, 0.0, self.spawn_yaw) if q is None
                  else quat_normalize(np.asarray(q, float).copy()))
        self.ab = np.zeros(3)
        self.wb = np.zeros(3)
        self.P = np.diag(np.array([
            SIGMA_P0, SIGMA_P0, SIGMA_P0,
            SIGMA_V0, SIGMA_V0, SIGMA_V0,
            # The dtheta block is expressed in the BODY frame, so at a level
            # attitude its z-component IS the yaw uncertainty -- hence the
            # anisotropic diagonal (spec SS5.7).
            SIGMA_RP0, SIGMA_RP0, SIGMA_Y0,
            SIGMA_AB0, SIGMA_AB0, SIGMA_AB0,
            SIGMA_WB0, SIGMA_WB0, SIGMA_WB0]) ** 2)
        # noise scalars, instance-level so a replay can sweep them
        self.sigma_a = SIGMA_A
        self.sigma_w = SIGMA_W
        self.sigma_aw = SIGMA_AW
        self.sigma_ww = SIGMA_WW
        self.sigma_prw = SIGMA_PRW    # closerange fix: position model-error walk
        self.sigma_prw_z_scale = SIGMA_PRW_Z_SCALE  # gate-0 fix: anisotropic z walk
        self.sigma_aw_z_scale = SIGMA_AW_Z_SCALE    # gate-0 fix v2: anisotropic accel-bias-z walk
        self.sigma_ab0_z_scale = SIGMA_AB0_Z_SCALE  # gate-0 fix v2b: arm-time bias-z prior re-inflation
        # ACCEL SCALE (issue #18): per-axis specific-force scale in predict. Instance-
        # level so a replay/flight can sweep it. [1,1,1] => byte-identical.
        self.accel_scale = ACCEL_SCALE.copy()
        # HOTPATH (A) cache: diag(accel_scale), rebuilt only when the source
        # array OBJECT is rebound (every writer does `e.accel_scale =...`).
        # MERGE: the gyro-map-identity cache that hotpath initialised here was
        # REMOVED -- captsperf's `gyro_map` property setter (line ~755 and the
        # setter below) already owns that flag, and re-initialising it here
        # would clobber the setter's verdict for a non-identity map.
        self._Dsa_src = None
        self._Dsa = None
        # integration bookkeeping
        self._prev_a = None
        self._prev_w = None
        self._last_k = np.ones(3)
        self.t_us = None
        # rewind buffer: list of dicts, oldest first
        self._buf = []
        self._abz_inflate_us = None      # epoch of the arm-time bias-z inflation (set_armed)
        self._t_reset_us = None          # epoch of the last pose reset (mark_reset): nothing rewinds past it
        self.n_stale = 0                 # measurements dropped as captured before a reset or the buffer
        # CAPTS BATCH: the open rewind_scope (or None). See rewind_scope.
        self._rw_scope = None
        # at-rest / arming
        self.armed = False
        self._rest_since = None
        self.at_rest = False
        # R5 FIX 1: launch-window triangulation-baseline anchor. Recorded on the
        # at-rest->armed transition; launch_state() reports translation + elapsed
        # since arm so a range-degenerate single-gate fix can be distrusted until
        # a parallax baseline exists (ekf.update_landmark). None => not armed.
        self._arm_p = None
        self._arm_us = None
        # health / instrumentation
        self.n_predict = 0
        self.n_dt_reject = 0
        self.ab_sanity_hits = 0
        self.updates = []            # UpdateResult log (bounded)
        self._nis_acc = {}           # name -> [sum, n, n_beyond95, n_reject]
        self.last_update = None
        self.w_body = np.zeros(3)    # latest bias-corrected body rate
        self.a_body = np.zeros(3)    # latest bias-corrected specific force
        self.last_a_world = np.zeros(3)
        self.g_ned = G_NED.copy()    # gravity used in propagation; magnitude re-seeded at rest
        self.g_seed = None           # |a| the seed measured, or None if the constant is in use
        # correlated-measurement-error states (ColoredBias; gsc-corrfus): kept across reset() once enabled, emptied
        cb = getattr(self, 'cb', None)
        self.cb = None if cb is None else ColoredBias(cb.tau, cb.max_slots, cb.drop_tau, cb.consider)

    def enable_colored_bias(self, tau_s, max_slots=4, drop_tau=5.0, consider=False):
        """Turn on the ColoredBias states (idempotent for the same settings). The C++ classes override this (the
        same states, held in the core: eskf15_native.py)."""
        if self.cb is not None:
            if (self.cb.tau, self.cb.max_slots, self.cb.drop_tau, self.cb.consider) != \
                    (float(tau_s), int(max_slots), float(drop_tau), bool(consider)):
                raise ValueError("enable_colored_bias: already on with other settings")
            return self.cb
        self.cb = ColoredBias(tau_s, max_slots, drop_tau, consider)
        return self.cb

    def _cb_on(self):
        return self.cb is not None and self.cb.m > 0

    def _cb_admit(self, key, const=False):
        """A measurement of track `key` now: drop the silent slots, then give the track a slot (or mark it seen).
        const: a new slot is a random constant (ColoredBias, constant slots)."""
        cb = self.cb
        cb.prune(self.t_us)
        i = cb.slot(key)
        if i is None:
            cb.add(key, self.t_us, const=const)
        else:
            cb.last_us[i] = self.t_us

    def _cb_zero_rows(self, rows):
        """Zero the error states' `rows` of X = cov(dx, u): a fresh prior on those states is uncorrelated with u."""
        if self.cb is not None and self.cb.m:
            for i in rows:
                self.cb.X[i, :] = 0.0

    # ------------------------------------------------------------ accessors --
    @property
    def R(self):
        return quat_to_rot(self.q)

    def state(self):
        return (self.p.copy(), self.v.copy(), self.q.copy(),
                self.ab.copy(), self.wb.copy())

    def pos_cov(self):
        return self.P[IP, IP].copy()

    def inject_collision_burst(self, sig_v, sig_theta=0.0, sig_wb=0.0):
        """RELOC piece A: event-triggered process-noise burst (covariance
        inflation) for an unmodeled COLLISION impulse. Adds isotropic variance to
        the velocity (and optionally attitude / gyro-bias) error states:

            P  <-  P + diag(0, sig_v^2 I, sig_theta^2 I, 0, sig_wb^2 I)

        This is the standard KF process-noise time-update term applied as a
        one-shot at a detected event (Maybeck 1982 Vol.2 Ch.10, fault-adaptive
        filtering). The STATE MEAN is left untouched -- the impulse direction is
        unknown, so the honest statement is "velocity is now uncertain by sig_v",
        not a point correction. The chi-square acceptance gates
        (S = H P H^T + V) widen automatically, so a subsequent meter-scale gate
        sighting is admitted with the same filter equations, no mode switch.

        sig_v is the dominant, unambiguously-correct term: a contact impulse is
        far briefer than the IMU sample interval, so the velocity jump is NOT
        seen by strapdown integration -- the filter's velocity is wrong by ~dv,
        which propagates into position over the following predict steps (F couples
        p to v), opening the position/landmark gate. sig_theta additionally opens
        the landmark bearing gate PROMPTLY (landmark S depends on P_theta). All
        magnitudes are measured -- see reloc.collision_burst_sigmas."""
        if sig_v and sig_v > 0.0:
            self.P[IV, IV] = self.P[IV, IV] + np.eye(3) * float(sig_v) ** 2
        if sig_theta and sig_theta > 0.0:
            self.P[ITH, ITH] = self.P[ITH, ITH] + np.eye(3) * float(sig_theta) ** 2
        if sig_wb and sig_wb > 0.0:
            self.P[IWB, IWB] = self.P[IWB, IWB] + np.eye(3) * float(sig_wb) ** 2
        self.P = 0.5 * (self.P + self.P.T)

    def inject_coast_pos_walk(self, sig_prw, dt):
        """COAST-GATED position random walk (2026-07-28, slalom smug-P repair).

        Same event-triggered covariance-inflation family as
        inject_collision_burst above (Maybeck 1982 fault-adaptive filtering),
        but CONTINUOUS while the triggering condition holds: called by the
        vision worker only while time-since-last-ACCEPTED-fix exceeds the
        coast threshold, it adds the position-walk variance the nominal
        SIGMA_PRW understates during observation gaps:

            P[p,p]  <-  P[p,p] + (sig_prw^2 * dt) I

        Motivation: through the g8->g9 S-turn the
        filter coasts ~2.5 s believing sigma_p ~0.6 m (SIGMA_PRW=0.4) while the
        true error reaches 1.1+ m; JCBB's own NIS gates (which honestly carry
        P) then reject the true g9 sighting -- the association vicious circle.
        Widening P only while blind lets the gates open exactly when needed;
        the first accepted fix collapses P and the term disarms itself. The
        state mean is untouched. No-op for sig_prw or dt <= 0."""
        if sig_prw and sig_prw > 0.0 and dt and dt > 0.0:
            self.P[IP, IP] = self.P[IP, IP] + np.eye(3) * (float(sig_prw) ** 2
                                                           * float(dt))
            self.P = 0.5 * (self.P + self.P.T)

    def joint_landmark_nis(self, items):
        """RELOC piece B (JCBB kernel): joint NIS of a set of simultaneous
        known-landmark sightings under the FULL joint innovation covariance,
        including the pose cross-correlations that make identity pose-robust.

            items = [(pos_body_i, p_L_i, V_i), ...]
            H = stack(landmark_H(p_L_i)),  r = stack(pos_body_i - h0_i)
            S = H P H^T + blkdiag(V_i)        (Neira-Tardos eq. 6)
            nis = r^T S^{-1} r,  dof = 3*len(items)

        The off-diagonal H_i P H_j^T blocks are the shared-pose common mode; S^-1
        discounts it, so a coherent pose offset does NOT inflate nis -- only a
        RELATIVE geometry mismatch does. Returns (nis, dof); (inf, dof) if S is
        singular."""
        if not items:
            return 0.0, 0
        Hs, rs, Vs = [], [], []
        for pos_body, p_L, V in items:
            H, h0 = self.landmark_H(p_L)
            Hs.append(H)
            rs.append(np.asarray(pos_body, float) - h0)
            Vs.append(np.atleast_2d(np.asarray(V, float)))
        Hb = np.vstack(Hs)
        rb = np.concatenate(rs)
        m = len(rb)
        Vb = np.zeros((m, m))
        off = 0
        for V in Vs:
            k = V.shape[0]
            Vb[off:off + k, off:off + k] = V
            off += k
        S = Hb @ self.P @ Hb.T + Vb
        S = 0.5 * (S + S.T)
        try:
            nis = float(rb @ np.linalg.solve(S, rb))
        except np.linalg.LinAlgError:
            return float('inf'), len(rb)
        return nis, len(rb)

    def launch_state(self):
        """R5 FIX 1: (baseline_m, elapsed_s) since the at-rest->armed transition,
        or (None, None) before arm. baseline_m = ||p - p_arm|| is the camera
        translation (parallax baseline) available for range triangulation;
        elapsed_s is the wall of sim-time since arm (from t_us), used only as a
        conservative window cap."""
        if self._arm_p is None:
            return None, None
        base = float(np.linalg.norm(self.p - self._arm_p))
        el = None
        if self._arm_us is not None and self.t_us is not None:
            el = (self.t_us - self._arm_us) * 1e-6
        return base, el

    def euler(self):
        return quat_to_euler(self.q)

    # -------------------------------------------------------- initialisation --
    def seed_from_rest(self, a_m, w_samples=None, yaw=None):
        """Spec SS5.7 initialisation at spawn (drone at rest on the pad).

        a_m: the MOUNT-APPLIED at-rest specific force (body frame B). With
        R_mount calibrated from that same sample this is ~[0,0,-9.81], so the
        levelling is a no-op by construction -- which is exactly the assertion
        `test_at_rest_specific_force_is_gravity` makes. A wrongly-composed mount
        shows up here as a ~3.0 m/s^2 (= g sin 17.8 deg) phantom.

        w_samples: at-rest gyro samples (mount-applied) -> seeds w_b with their
        mean (the ONLY hard initial gyro-bias information available).

        |a_m| also becomes the gravity magnitude the propagation subtracts (when
        G_FROM_SEED and within G_SEED_TOL of 9.81), so the accelerometer's absolute
        scale and its temperature drift cancel instead of integrating into height.
        """
        a_m = np.asarray(a_m, float) * self.accel_scale     # the sensor predict() integrates
        n = float(np.linalg.norm(a_m))
        if G_FROM_SEED and abs(n - 9.81) < G_SEED_TOL:
            self.g_ned = np.array([0.0, 0.0, n])
            self.g_seed = n
        else:
            self.g_ned = G_NED.copy()
            self.g_seed = None
        if n > 1e-6:
            # roll/pitch from the measured gravity direction; yaw from the known
            # spawn convention (gravity carries no yaw information).
            u = a_m / n                          # ~[0,0,-1] body down
            roll = math.atan2(-u[1], -u[2])
            pitch = math.atan2(u[0], math.hypot(u[1], u[2]))
            self.q = euler_to_quat(roll, pitch,
                                   self.spawn_yaw if yaw is None else float(yaw))
        elif yaw is not None:
            self.q = euler_to_quat(0.0, 0.0, float(yaw))
        if w_samples is not None and len(w_samples):
            self.wb = np.mean(np.asarray(w_samples, float), axis=0)
        self.ab = np.zeros(3)
        self.mark_reset()
        return self

    def at_rest_residual(self, a_m):
        """|| R(q)(a_m - a_b) + g ||  -- the two-frames-trap guard (spec SS5.0).
        At rest this must be < 0.10 m/s^2; a mount composed against the wrong
        attitude fails it by ~3.00 m/s^2."""
        a_m = np.asarray(a_m, float) * self.accel_scale
        return float(np.linalg.norm(self.R @ (a_m - self.ab) + self.g_ned))

    # ----------------------------------------------------------- propagation --
    def predict(self, a_m, w_m, dt, t_us=None, a_rest=None):
        """One IMU sample. a_m/w_m: MOUNT-APPLIED body-frame specific force
        [m/s^2] and body rate [rad/s] (see the frame contract). dt from the
        SIM's imu_us deltas, never wall time.

        a_rest: the specific force the at-rest test reads, when a_m is not the
        sample itself (the C++ estimator's ESKF15_ACC_LAG_S lead: it amplifies
        the accelerometer's count steps ~3.6x); None: a_m.

        Returns True if the sample was integrated."""
        a_m = np.asarray(a_m, float)
        w_m = np.asarray(w_m, float)
        if not (np.all(np.isfinite(a_m)) and np.all(np.isfinite(w_m))):
            return False
        if not np.isfinite(dt) or dt <= 0.0:
            self.n_dt_reject += 1
            return False
        if dt > DT_MAX:
            # A dropped-packet gap. Integrating a stale a_m across it is worse
            # than admitting ignorance: SKIP the sample and inflate P by the gap
            # (spec SS5.7). The nominal state coasts on its last velocity.
            self.n_dt_reject += 1
            self._inflate_for_gap(dt)
            self.t_us = t_us if t_us is not None else self.t_us
            self._prev_a = None
            self._prev_w = None
            return False

        # corrections C2/C3, applied in ONE place so both are auditable:
        #   w_used = gyro_scale.* (gyro_map @ w_m - w_b)
        # Both default to no-ops (identity map, unit scale).
        M = self._gyro_map
        k = self.gyro_scale
        w_raw = w_m                      # buffered RAW so a rewind cannot
        # MERGE (hotpath x captsperf): both branches cached this np.allclose.
        # captsperf's SETTER-side cache wins -- it is strictly stronger than
        # hotpath's object-identity check (it cannot be defeated by a rebind to
        # an equal-but-distinct array) and costs nothing per tick. hotpath's
        # duplicate was dropped; see the gyro_map property below.
        if not self._gyro_map_is_eye:                         # double-apply M
            w_m = M @ w_m
        a_prev = self._prev_a if self._prev_a is not None else a_m
        w_prev = self._prev_w if self._prev_w is not None else w_m

        # ---- nominal (Sola eqs. 260a-260e, integrated per App. C) ----
        # ACCEL SCALE (issue #18): a_corr = accel_scale.* (a_m - a_b), applied to
        # BOTH the current and previous sample so the midpoint a_eff is a coherent
        # scaled quantity. accel_scale = [1,1,1] => elementwise *1.0 => byte-identical.
        sA = self.accel_scale
        ac = sA * (a_m - self.ab)
        wc = k * (w_m - self.wb)
        ac_prev = sA * (a_prev - self.ab)
        wc_prev = k * (w_prev - self.wb)
        self.a_body = ac.copy()
        self.w_body = wc.copy()

        half_step = (self.integration != 'euler')
        if self.integration == 'euler':
            dtheta = wc * dt
            R_eff = quat_to_rot(self.q)
            a_eff = ac
        else:
            # MIDPOINT / two-sample coning (spec SS5.2 mandates this: at the
            # measured ~60 Hz with 8.9-23.8 ms jitter and race body rates, the
            # first-order form is the weakest link -- Novak runs 400 Hz,
            # AlphaPilot 430 Hz).
            w_mid = 0.5 * (wc_prev + wc)
            # MERGE (hotpath x captsperf): both branches replaced np.cross with
            # the same explicit expression (hotpath via a `_cross3` helper).
            # ONE copy kept -- captsperf's inline form, already certified in the
            # main tree by capnone-identity; hotpath's helper was dropped.
            # np.cross on two 3-vectors costs ~14 us of dispatch/moveaxis for
            # six multiplies; the explicit form is the IDENTICAL float ops in
            # the identical order (numpy's own 3-vector kernel), bit-for-bit.
            dtheta = w_mid * dt + (dt * dt / 12.0) * np.array([
                wc_prev[1] * wc[2] - wc_prev[2] * wc[1],
                wc_prev[2] * wc[0] - wc_prev[0] * wc[2],
                wc_prev[0] * wc[1] - wc_prev[1] * wc[0]])
            q_half = quat_normalize(quat_mul(self.q, quat_from_rotvec(0.5 * dtheta)))
            R_eff = quat_to_rot(q_half)
            a_eff = 0.5 * (ac_prev + ac)

        a_world = R_eff @ a_eff + self.g_ned
        self.last_a_world = a_world.copy()

        # Covariance propagation is linearised about the SAME operating point
        # the nominal step used, so F_x is the true Jacobian of this propagator
        # (proven numerically in test_eskf15).
        self._propagate_cov(R_eff, a_eff, dtheta, dt, half_step, k)

        self.p = self.p + self.v * dt + 0.5 * a_world * dt * dt
        self.v = self.v + a_world * dt
        self.q = quat_normalize(quat_mul(self.q, quat_from_rotvec(dtheta)))
        # a_b, w_b are constant in the nominal model (random walk in the error).

        self._prev_a = a_m.copy()
        self._prev_w = w_m.copy()        # POST-map (same space as w_mid above)
        self.t_us = t_us if t_us is not None else self.t_us
        self.n_predict += 1

        # RELOCJERK first-motion launch relief (see the arm hook): one-shot
        # deterministic covariance relief when the drone has actually left the
        # pad (baseline > 0.3 m since arm) -- the moment the ramp grazes used
        # to fire, minus the event randomness. RELOC_ARM_SIG_V=0 (default) off.
        if (self._arm_p is not None
                and not getattr(self, '_launch_relief_done', True)):
            if float(np.linalg.norm(self.p - self._arm_p)) > 0.3:
                self._launch_relief_done = True
                _sv = _envf('RELOC_ARM_SIG_V', 0.0)
                if _sv > 0.0:
                    self.inject_collision_burst(
                        _sv, sig_theta=_envf('RELOC_ARM_SIG_TH', 0.11))
                    print(f"[RELOC][MOTIONBURST] first-motion relief "
                          f"sig_v={_sv:.3f}", flush=True)

        if float(np.linalg.norm(self.ab)) > AB_SANITY:
            # LOG AND FLAG, never clamp silently (spec SS5.6).
            self.ab_sanity_hits += 1

        # rest state first, so the snapshot carries it and a rewind restores it (a replay
        # used to re-add the replayed span to the live _rest_since: counted twice)
        a_rest = a_m if a_rest is None else np.asarray(a_rest, float)
        self._update_rest_state(a_rest, w_m, dt)
        self._push_snapshot(t_us, dt, a_m, w_raw, a_rest)
        return True

    # PREDICT HOT PATH (captsperf, 2026-07-30). `predict` is ~180 us of small-
    # numpy work and is run 111 times/s by the IMU thread AND once per replayed
    # sample by every rewind, so it is the single most leveraged function in the
    # estimator. `np.allclose(gyro_map, eye(3))` alone cost ~30 us EVERY tick to
    # re-derive an answer that only changes when the map is reassigned; cache it
    # on the setter. BIT-IDENTICAL: the branch taken is unchanged, only how the
    # branch condition is computed.
    @property
    def gyro_map(self):
        return self._gyro_map

    @gyro_map.setter
    def gyro_map(self, M):
        self._gyro_map = M
        self._gyro_map_is_eye = bool(M is None or np.allclose(M, np.eye(3)))

    def transition_matrix(self, R_eff, a_eff, dtheta, dt, half_step, k=None):
        """F_x -- the EXACT first-order Jacobian of THIS propagator.

        Base form is Sola eq. 270 (with the gravity block removed). Three
        refinements over the literal equation, each of which the numerical
        Jacobian in test_eskf15 demonstrates is needed for THIS propagator:

        (1) [ITH, IWB] = -J_r(dtheta) dt, not -I dt. Sola eq. 270 uses -I; the
            right-Jacobian factor is the exact derivative of Exp(dtheta + d)
            w.r.t. d, and at race body rates over 16.7 ms it accounts for the
            dominant residual (~2.6e-4 vs machine precision).
        (2) [IP/IV, ITH] carry a trailing Exp(dtheta/2)^T when the midpoint
            integrator is used, because there R_eff is the HALF-STEP rotation
            R{q (x) q{dtheta/2}}, and a local perturbation dtheta of q arrives
            at R_eff conjugated by that half step.
        (3) [IP/IV, IWB] pick up the gyro-bias dependence of that same half-step
            rotation (midpoint only), ~1/2 dt^2 R [a]_x J_r.

        SPEC DISCREPANCY, resolved by measurement. estimator_spec SS5.3's F_x has
        ZERO in [dp, dtheta] and [dp, da_b], but SS5.6.3's own argument for why a
        bias is distinguishable from a velocity error quotes
        d(dp)/d(da_b) = -1/2 R dt^2 -- the second-order term. Since the nominal
        step integrates p with +1/2 a dt^2, the second-order blocks are what the
        numerical Jacobian of this propagator actually is. They are included
        (default), and `second_order_pos_jacobian=False` reproduces the literal
        SS5.3 form for comparison.

        (4) The gyro-scale parameter `k` (correction C2) enters every gyro-bias
            block as diag(k), because dtheta = k .* (w_m - w_b) dt. With the
            default k = 1 this is the identity and the blocks are unchanged.
        """
        Dk = _EYE3 if k is None else np.diag(np.asarray(k, float))
        F = _EYE15.copy()
        F[IP, IV] = _EYE3 * dt
        S_a = skew(a_eff)
        Jr = _right_jacobian(dtheta)
        M = quat_to_rot(quat_from_rotvec(0.5 * dtheta)).T if half_step else _EYE3
        # ACCEL SCALE (issue #18): a_world = R (s_a.* (a_m - a_b)) + g, so the
        # velocity/position sensitivity to the accel bias picks up diag(s_a):
        # d(a_world)/d(a_b) = -R diag(s_a). a_eff is ALREADY scaled, so the [IV,ITH]
        # block needs no change. diag(s_a)=I at the default => -R_eff, byte-identical.
        # HOTPATH (A): accel_scale is a per-flight constant; rebuild diag(s_a)
        # only when the array OBJECT changes (identity check -- no per-tick
        # comparison cost, and any assignment to self.accel_scale rebinds it).
        if self._Dsa_src is not self.accel_scale:
            self._Dsa_src = self.accel_scale
            self._Dsa = np.diag(self.accel_scale)
        Dsa = self._Dsa
        F[IV, ITH] = -R_eff @ S_a @ M * dt
        F[IV, IAB] = -R_eff @ Dsa * dt
        F[ITH, ITH] = quat_to_rot(quat_from_rotvec(dtheta)).T
        F[ITH, IWB] = -Jr @ Dk * dt
        if half_step:
            Jr_h = _right_jacobian(0.5 * dtheta)
            F[IV, IWB] = 0.5 * dt * dt * (R_eff @ S_a @ Jr_h @ Dk)
        if self.second_order_pos_jacobian:
            F[IP, ITH] = -0.5 * R_eff @ S_a @ M * dt * dt
            F[IP, IAB] = -0.5 * R_eff @ Dsa * dt * dt
            if half_step:
                F[IP, IWB] = 0.25 * dt ** 3 * (R_eff @ S_a @ Jr_h @ Dk)
        return F

    def _propagate_cov(self, R_eff, a_eff, dtheta, dt, half_step=False, k=None):
        """P <- F_x P F_x^T + F_i Q_i F_i^T   (Sola eqs. 269-271, g block removed)."""
        F = self.transition_matrix(R_eff, a_eff, dtheta, dt, half_step, k)
        self._last_F = F
        self._last_k = np.ones(3) if k is None else np.asarray(k, float)
        P = F @ self.P @ F.T
        # Perturbation impulses (Sola eqs. 262-265 / 457): every sigma is a density,
        # so each block grows as sigma^2 dt per step whatever the IMU rate.
        vi = (self.sigma_a ** 2) * dt
        th = (self.sigma_w ** 2) * dt
        ai = (self.sigma_aw ** 2) * dt
        wi = (self.sigma_ww ** 2) * dt
        _q = np.empty(NX)
        _prw_diag = np.array([1.0, 1.0, self.sigma_prw_z_scale ** 2])
        _q[IP] = _prw_diag * ((self.sigma_prw ** 2) * dt)
        _q[IV] = vi
        _q[ITH] = (self._last_k ** 2) * th
        _q[IAB] = np.array([1.0, 1.0, self.sigma_aw_z_scale ** 2]) * ai
        _q[IWB] = wi
        P[_DIAG_IDX, _DIAG_IDX] += _q
        self.P = 0.5 * (P + P.T)
        if self.cb is not None and self.cb.m:
            self.cb.decay(dt, F)                      # ColoredBias: X <- F X rho, B, u (gsc-corrfus)

    def _inflate_for_gap(self, gap_s):
        """A skipped gap: grow P as if the state had been propagated blind over it,
        the noise densities integrated as random walks (velocity sigma_a^2 g, its
        position sigma_a^2 g^3/3 plus the velocity already in P carried g^2)."""
        g = float(min(max(gap_s, 0.0), 5.0))
        va = self.sigma_a ** 2
        prw = self.sigma_prw ** 2          # position model-error walk (density)
        P = self.P.copy()
        _prw_z = np.array([1.0, 1.0, self.sigma_prw_z_scale ** 2])  # gate-0 fix
        P[IP, IP] += np.eye(3) * (va * g ** 3 / 3.0
                                  + float(np.trace(self.P[IV, IV])) / 3.0 * g * g)
        P[IP, IP] += np.diag(_prw_z) * (prw * g)  # closerange fix: position walk
        P[IV, IV] += np.eye(3) * (va * g)
        P[ITH, ITH] += np.eye(3) * (self.sigma_w ** 2 * g)
        # GATE-0 FIX v2: anisotropic accel-bias-z walk over the gap (1.0 = iso).
        P[IAB, IAB] += np.diag([1.0, 1.0, self.sigma_aw_z_scale ** 2]) * (self.sigma_aw ** 2 * g)
        P[IWB, IWB] += np.eye(3) * (self.sigma_ww ** 2 * g)
        self.P = 0.5 * (P + P.T)
        if self.cb is not None and self.cb.m:
            self.cb.decay(g)                          # ColoredBias over the skipped gap (the state coasts: F ~ I)

    # ------------------------------------------------------- rewind & replay --
    def _push_snapshot(self, t_us, dt, a_m, w_m, a_rest=None):
        """Ring buffer for out-of-sequence measurements (spec SS5.5; the
        implementation pattern is Lynen et al. 2013 / ethzasl_msf). Each entry
        is the POST-propagation state at that sample's epoch, plus the inputs
        needed to re-propagate forward from it."""
        if t_us is None:
            return
        self._buf.append({
            't_us': int(t_us), 'dt': float(dt),
            'a': np.asarray(a_m, float).copy(), 'w': np.asarray(w_m, float).copy(),
            'a_rest': np.asarray(a_m if a_rest is None else a_rest, float).copy(),
            'p': self.p.copy(), 'v': self.v.copy(), 'q': self.q.copy(),
            'ab': self.ab.copy(), 'wb': self.wb.copy(), 'P': self.P.copy(),
            'pa': None if self._prev_a is None else self._prev_a.copy(),
            'pw': None if self._prev_w is None else self._prev_w.copy(),
            'rs': self._rest_since, 'ar': self.at_rest,
            'cb': None if self.cb is None else self.cb.copy(),
            'pad': None,            # the updates made at this epoch (_mark_pad, a list), re-applied on replay
        })
        horizon = REWIND_BUF_S * 1e6
        t_new = self._buf[-1]['t_us']
        while len(self._buf) > 2 and (t_new - self._buf[0]['t_us']) > horizon:
            self._buf.pop(0)

    def _restore(self, e):
        self.p = e['p'].copy(); self.v = e['v'].copy(); self.q = e['q'].copy()
        self.ab = e['ab'].copy(); self.wb = e['wb'].copy(); self.P = e['P'].copy()
        self._prev_a = None if e['pa'] is None else e['pa'].copy()
        self._prev_w = None if e['pw'] is None else e['pw'].copy()
        self.t_us = e['t_us']
        self._rest_since = e.get('rs')
        self.at_rest = e.get('ar', False)
        if self.cb is not None:
            # an epoch buffered before the states were enabled had none: empty
            c = e.get('cb')
            self.cb = (c.copy() if c is not None
                       else ColoredBias(self.cb.tau, self.cb.max_slots, self.cb.drop_tau, self.cb.consider))

    def _mark_pad(self, rec):
        """An update made outside `predict` (at-rest, ZUPT, the FC's level) has just
        corrected the state at the newest epoch. Write the corrected state into that
        buffer entry and note the update there, so a rewind anchored on it restores the
        correction and a replay through it applies the update again. Without this, every
        gate fix rewound past those updates and replayed with `predict` alone, dropping
        them (the same class of bug as SIGMA_AB0_Z_SCALE's, 2026-09-18). In flight that
        was every level_fc made in the ~150 ms before each fix (2026-09-19)."""
        if not self._buf or self._buf[-1]['t_us'] != self.t_us:
            return
        e = self._buf[-1]
        e['p'] = self.p.copy(); e['v'] = self.v.copy(); e['q'] = self.q.copy()
        e['ab'] = self.ab.copy(); e['wb'] = self.wb.copy(); e['P'] = self.P.copy()
        if self.cb is not None:
            e['cb'] = self.cb.copy()
        e['pad'] = (e['pad'] or []) + [rec]

    def mark_reset(self):
        """The state was just overwritten outside the filter (a pose from the start gate,
        a LOST start, a relocalisation). Nothing may rewind past this epoch: a fix
        captured before it would restore the pre-reset state and undo it (0092: the start
        pose from gate 1 undone by the next frame, captured 14 ms before it). The buffer
        is emptied and such fixes are dropped as stale (`n_stale`)."""
        self._buf = []
        self._t_reset_us = self.t_us

    def reanchor(self, p=None, v=None, q=None, sigma_p=None, sigma_v=None,
                 sigma_yaw=None, why=""):
        """Overwrite the pose from outside the filter, and say so.

        The relocaliser, the start pose from gate 1 and a LOST start all did this
        by reaching into the filter -- writing eskf.p / eskf.q and slicing eskf.P
        with THIS module's IP/IV/ITH constants from inside map_fusion, and calling
        the private _stale(). It worked only because the native class's arrays are
        copy-on-write views. The arithmetic is unchanged; it lives here now,
        because the filter owns its own state and its own slice layout.

        Blocks are written in one order and symmetrised once. They are disjoint
        (IP, IV and the yaw row/column), so the matrix is the same one the three
        call sites built between them.

        `why` is for the caller's log line; nothing here reads it.
        """
        if q is not None:
            self.q = quat_normalize(np.asarray(q, float).copy())
        if p is not None:
            self.p = np.asarray(p, float).copy()
        if v is not None:
            self.v = np.asarray(v, float).copy()
        if sigma_p is not None:
            self.P[IP, :] = 0.0
            self.P[:, IP] = 0.0
            self.P[IP, IP] = np.eye(3) * float(sigma_p) ** 2
        if sigma_v is not None:
            self.P[IV, :] = 0.0
            self.P[:, IV] = 0.0
            self.P[IV, IV] = np.eye(3) * float(sigma_v) ** 2
        if sigma_yaw is not None:
            z = ITH.start + 2
            self.P[z, :] = 0.0
            self.P[:, z] = 0.0
            self.P[z, z] = float(sigma_yaw) ** 2
        self.P = 0.5 * (self.P + self.P.T)
        # a fresh prior is uncorrelated with the bias states too (the same rows zeroed as in P)
        self._cb_zero_rows((list(range(IP.start, IP.stop)) if sigma_p is not None else [])
                           + (list(range(IV.start, IV.stop)) if sigma_v is not None else [])
                           + ([ITH.start + 2] if sigma_yaw is not None else []))
        # a fix captured before now must not rewind past this and undo it
        self.mark_reset()

    def is_stale(self, cap_us):
        """Public form of _stale, so the fusion stage stops calling a private."""
        return self._stale(cap_us)

    def _stale(self, cap_us):
        """Captured before the last reset, or before the oldest buffered epoch: no state
        to apply it at, and applying it at `now` would fuse an old measurement as new."""
        if cap_us is None:
            return False
        cap = int(cap_us)
        if self._t_reset_us is not None and cap < self._t_reset_us:
            return True
        return len(self._buf) >= 2 and cap < self._buf[0]['t_us']

    def _rewind_begin(self, cap_us):
        """Restore the buffered state at the epoch nearest `cap_us` and truncate
        the buffer there. Returns `(tail, rewound_ms)` -- hand `tail` back to
        `_rewind_end` to re-propagate -- or None when the buffer cannot serve
        `cap_us` (caller then applies at `now`)."""
        if cap_us is None or len(self._buf) < 2:
            return None
        cap = int(cap_us)
        if cap <= self._buf[0]['t_us'] or cap >= self._buf[-1]['t_us']:
            return None
        # largest index with t_us <= cap, then the nearer of it and the next
        k = 0
        for i, e in enumerate(self._buf):
            if e['t_us'] <= cap:
                k = i
            else:
                break
        if self._buf[k + 1]['t_us'] - cap < cap - self._buf[k]['t_us']:
            k += 1
        tail = self._buf[k + 1:]
        rewound_ms = (self._buf[-1]['t_us'] - self._buf[k]['t_us']) * 1e-3
        self._restore(self._buf[k])
        self._buf = self._buf[:k + 1]
        return tail, rewound_ms

    def _rewind_end(self, tail):
        # ANCHOR WRITE-BACK -- the general half of the same-epoch clobber repair
        # (captsperf/auditfix merge, 2026-07-30). `_buf[-1]` is the anchor this
        # rewind restored from, and it still holds the state as it was BEFORE
        # the update. The update has just corrected the state AT that epoch, so
        # that IS the anchor's state now. Without this, a LATER rewind to the
        # same epoch restores the stale anchor and REVERTS this correction --
        # which is exactly what made every update but a frame's last one a no-op
        # under VIS_CAP_TS=1.
        #
        # `dt/a/w/pa/pw` are deliberately NOT touched: they describe the
        # propagation INTO this epoch and the inputs for the next step, neither
        # of which a measurement update changes.
        #
        # `rewind_scope` batching remains the PERFORMANCE fix (one restore +
        # one replay per frame instead of 2*S); this is the CORRECTNESS fix that
        # makes any residual un-batched same-epoch rewind compose anyway.
        if self._buf:
            e = self._buf[-1]
            e['p'] = self.p.copy()
            e['v'] = self.v.copy()
            e['q'] = self.q.copy()
            e['ab'] = self.ab.copy()
            e['wb'] = self.wb.copy()
            e['P'] = self.P.copy()
            if self.cb is not None:
                e['cb'] = self.cb.copy()
        for e in tail:
            self.predict(e['a'], e['w'], e['dt'], e['t_us'], e.get('a_rest'))
            if self._abz_inflate_us is not None and e['t_us'] == self._abz_inflate_us:
                self._inflate_abz()          # the arm-time prior, re-applied at its epoch
            for ev in e.get('pad') or ():    # the updates made at this epoch, again, in order
                if ev[0] == 'rest':
                    self._apply_rest(ev[1], ev[2])
                elif ev[0] == 'zupt':
                    self._apply_zupt(ev[1])
                else:
                    self._apply_level_fc(ev[1], ev[2])
                self._mark_pad(ev)

    @contextlib.contextmanager
    def rewind_scope(self, cap_us):
        """ONE rewind+replay for EVERY measurement sharing a capture epoch.

        WHY (captsperf, 2026-07-30). Each `apply_at` costs a restore plus a full
        re-propagation of the IMU tail (~2 predicts at the flight operating
        point, and `predict` is ~180 us of small-numpy work). One camera frame
        carries S sightings and each sighting issues TWO updates (landmark +
        gate-normal), so the un-batched path paid 2*S rewinds of IDENTICAL depth
        per frame -- 4 rewinds ~= 1.8 ms of ekf_lock hold at S=2. That is the
        measured ~20-25% vision-fix-supply deficit of sub16g's VIS_CAP_TS arm.

        AND IT WAS WRONG. `_restore` reads `self._buf[k]`, which is the
        PRE-correction snapshot; nothing writes the corrected state back into
        it. So the second same-epoch `apply_at` restored the state as it was
        before the first one -- discarding it entirely, state AND covariance.
        Measured (test_capts PART 4): applying the same fix 1x, 2x and 4x
        through the un-batched rewind gives bit-identical p and P, while the
        at-now path accumulates normally. In flight that meant only the LAST
        update of each frame survived; every landmark position fix that was
        followed by its own gate-normal update was silently thrown away.

        EXACTNESS. This is not an approximation. Let x be the state at the
        capture epoch and u1..uM the frame's updates. A scope computes
        `propagate(uM(...u1(x)))`. M rewinds that composed correctly (i.e. the
        behaviour the un-batched code was WRITTEN to have) compute the same
        thing: each one restores the epoch state, applies its update, and
        re-propagates over the same tail from the same inputs, so the
        intermediate propagations are pure recomputation that the next rewind
        discards. Bit-identical, certified by test_capts PART 4's
        scope-vs-writeback equivalence check. The only behavioural change vs the
        SHIPPED code is that the discarded updates are no longer discarded.

        Yields True when the rewind engaged, False when it did not (buffer does
        not cover cap_us, or a scope is already open); in the False case the
        enclosed updates simply apply at `now`, exactly as `apply_at` falls back
        today -- except a stale cap_us (`_stale`), whose updates are all dropped.
        Re-propagation runs in `finally`, so an exception inside the scope cannot
        leave the filter parked in the past.

        Concurrency contract: identical to `apply_at`'s -- callers hold
        `ekf_lock`, so no `predict` can interleave with an open scope."""
        if self._rw_scope is not None or not CAPTS_BATCH:
            yield False
            return
        if self._stale(cap_us):
            # captured before a reset or the buffer: every update inside is dropped
            self._rw_scope = {'cap_us': int(cap_us), 'rewound_ms': float('nan'), 'n': 0, 'drop': True}
            try:
                yield False
            finally:
                self._rw_scope = None
            return
        st = self._rewind_begin(cap_us)
        if st is None:
            yield False
            return
        tail, rewound_ms = st
        self._rw_scope = {'cap_us': int(cap_us), 'rewound_ms': rewound_ms,
                          'n': 0}
        try:
            yield True
        finally:
            self._rw_scope = None
            self._rewind_end(tail)

    def apply_at(self, cap_us, fn):
        """Rewind-and-replay (spec SS5.5). Restore the buffered state at the
        epoch nearest `cap_us`, run `fn()` (a measurement update) THERE, then
        re-propagate through the buffered IMU samples back to `now`.

        This is exact and costs ~4 propagate steps at our latency. It replaces
        the entire `pose_at` / `obs_to_now` / `p_odom_at` / CAP_STAMP epoch-lock
        family of workarounds: there is no epoch mismatch left to patch.

        Inside an open `rewind_scope` the filter is ALREADY at the capture
        epoch, so `fn()` runs in place and the scope pays the single replay --
        see `rewind_scope` for the cost and the exactness argument.

        Falls back to applying at `now` when cap_us is newer than the buffer
        (and says so, via UpdateResult.rewound_ms == nan); drops it, unapplied, when
        it is older than the buffer or the last reset (`_stale`)."""
        sc = self._rw_scope
        if sc is not None and sc.get('drop') and cap_us is not None and int(cap_us) == sc['cap_us']:
            self.n_stale += 1
            return UpdateResult('stale', False, None, 0, rewound_ms=float('nan'))
        if sc is not None:
            r = fn()
            sc['n'] += 1
            if isinstance(r, UpdateResult):
                # Only claim the scope's depth for a measurement that actually
                # belongs to the scope's epoch; anything else rode along and is
                # reported as un-rewound rather than mis-attributed.
                r.rewound_ms = (sc['rewound_ms']
                                if (cap_us is not None
                                    and int(cap_us) == sc['cap_us'])
                                else float('nan'))
            return r
        if self._stale(cap_us):
            self.n_stale += 1
            return UpdateResult('stale', False, None, 0, rewound_ms=float('nan'))
        st = self._rewind_begin(cap_us)
        if st is None:
            r = fn()
            if isinstance(r, UpdateResult) and cap_us is not None \
                    and len(self._buf) >= 2:
                r.rewound_ms = float('nan')     # outside the buffer: not rewound
            return r
        tail, rewound_ms = st
        try:
            r = fn()
        finally:
            self._rewind_end(tail)
        if isinstance(r, UpdateResult):
            r.rewound_ms = rewound_ms
        return r

    # ------------------------------------------------------------ correction --
    def _record(self, res):
        self.last_update = res
        # [sum_nis, n_with_nis, n_beyond_95, n_rejected, n_offered]
        acc = self._nis_acc.setdefault(res.name, [0.0, 0, 0, 0, 0])
        acc[4] += 1
        if res.nis is not None and np.isfinite(res.nis):
            acc[0] += res.nis
            acc[1] += 1
            if res.nis > CHI2_95.get(res.dof, 7.815):
                acc[2] += 1
        if not res.accepted:
            acc[3] += 1
        self.updates.append(res)
        if len(self.updates) > 4000:
            del self.updates[:2000]
        return res

    def nis_stats(self, name=None):
        """(mean, n_with_nis, frac_beyond_95, frac_rejected) per channel.
        A CONSISTENT filter has mean ~= dof and ~5% beyond the 95% gate.

        frac_rejected is over ALL OFFERED updates, not just those that produced
        a NIS -- a sighting rejected before the innovation is even formed (e.g.
        the gate-normal +-60 deg rule) is still a rejection, and dividing it by
        the NIS count produced a nonsense >100% figure."""
        if name is None:
            tot = [0.0, 0, 0, 0, 0]
            for a in self._nis_acc.values():
                for i in range(5):
                    tot[i] += a[i]
            acc = tot
        else:
            acc = self._nis_acc.get(name, [0.0, 0, 0, 0, 0])
        n = max(acc[1], 1)
        n_off = max(acc[4], 1)
        return (acc[0] / n, acc[1], acc[2] / float(n), acc[3] / float(n_off))

    def _correct(self, H, r, V, name, dof, gate=True, allow_rewind_flag=0.0,
                 att_gain_scale=1.0, bias_gain_scale=1.0, consider=None, Hu=None):
        """Generic ESKF correction, Sola eqs. (274)-(276), Joseph form (SS6.1),
        injection (eq. 283) and reset (eqs. 285-288).

        H is taken DIRECTLY with respect to dtheta (spec SS5.4's recommended
        simplification), so Sola's X_dx / Q_dtheta chain rule is never needed --
        every measurement here has a closed-form d h / d dtheta.

        att_gain_scale (FIX 2, activation fix #2): scales the ATTITUDE ROWS
        (ITH) of the Kalman gain K before injection. 1.0 = full optimal coupling
        (the default, and what NORMAL/YAW/AT-REST attitude measurements use); a
        value < 1 partially or fully (0.0) removes the ability of THIS
        measurement's residual to move the attitude state. [h0]_x is kept in H
        regardless, so S (the gate/innovation covariance) is unchanged -- only
        the state correction is down-weighted. Joseph form is used, which stays
        PSD for ANY gain, so this remains a consistent (Schmidt-consider) update.

        bias_gain_scale (DRAG FUSION, 2026-07-21): same Schmidt-consider
        treatment for the ACCEL-BIAS ROWS (IAB). The rotor-drag pseudo-measurement
        f_body_xy = -D v_body loads the SAME measurement onto both v_body and the
        accel-bias-xy state (H has a +1 on IAB and -k R[:,ax] on IV), so the pair
        is unobservable from drag alone -- exactly the singular-Jacobian family the
        campaign hit with AccelBiasKF (the handover notes: "with drag it cannot separate accel
        bias from velocity drift"). bias_gain_scale=0.0 keeps the bias term in H
        (so S carries its uncertainty -- honest gating) but forbids the drag
        residual from MOVING the bias state; the bias stays anchored by
        ZUPT/at-rest/vision. Joseph form keeps P PSD for any gain.

        consider (aligned-fallback round 3, eskf_partial/hypothesis3.md; None = off, the code path unchanged): a
        (15 x m) ORTHONORMAL basis C of error-state directions that are CONSIDER states for this update (Schmidt):
        K <- (I - C C^T) K. H, S and the gate keep the full model, so C^T(I - KH) = C^T and C^T K = 0: C^T P C and
        the state along C are left EXACTLY as they were, whatever P's cross terms say.

        Hu (gsc-corrfus; only with ColoredBias slots in use): the measurement's (dof x 3m) map of the colored-bias
        states (None = zeros: it does not see them). Whenever slots are in use EVERY update runs the augmented
        update (_correct_aug), because each one moves the cross-covariance X; without slots this path is unchanged.
        """
        H = np.atleast_2d(np.asarray(H, float))
        r = np.asarray(r, float).reshape(-1)
        V = np.atleast_2d(np.asarray(V, float))
        if not (np.all(np.isfinite(H)) and np.all(np.isfinite(r))
                and np.all(np.isfinite(V))):
            return self._record(UpdateResult(name, False, None, dof))
        if self.cb is not None and self.cb.m:
            return self._correct_aug(H, r, V, name, dof, gate, att_gain_scale, bias_gain_scale, consider, Hu)

        PHt = self.P @ H.T
        S = H @ PHt + V
        S = 0.5 * (S + S.T)
        try:
            nis = float(r @ np.linalg.solve(S, r))
        except np.linalg.LinAlgError:
            return self._record(UpdateResult(name, False, None, dof))
        if not np.isfinite(nis):
            return self._record(UpdateResult(name, False, None, dof))

        inflate = 1.0
        if gate:
            hard = CHI2_999.get(dof, 16.266)
            soft = CHI2_95.get(dof, 7.815)
            if nis > hard:
                # HARD REJECT. Note what is deliberately NOT done: dx is never
                # clamped (that desynchronises P from the state -- the existing
                # code already knows this rule and it is kept).
                return self._record(UpdateResult(name, False, nis, dof,
                                                 innov=r))
            if nis > soft:
                inflate = nis / soft
                V = V * inflate
                S = H @ PHt + V
                S = 0.5 * (S + S.T)

        try:
            K = np.linalg.solve(S.T, PHt.T).T          # K = P H^T S^-1
        except np.linalg.LinAlgError:
            return self._record(UpdateResult(name, False, nis, dof))
        if att_gain_scale != 1.0 or bias_gain_scale != 1.0:
            # FIX 2 / DRAG: down-weight this measurement's ability to move the
            # attitude (ITH) and/or accel-bias (IAB) error states (Schmidt-consider
            # on those blocks). S already used the full H, so gating is unchanged;
            # only the injected correction is scaled. Joseph (below) keeps P PSD.
            K = K.copy()
            if att_gain_scale != 1.0:
                K[ITH, :] *= float(att_gain_scale)
            if bias_gain_scale != 1.0:
                K[IAB, :] *= float(bias_gain_scale)
        if consider is not None:
            C = np.asarray(consider, float).reshape(NX, -1)
            K = K - C @ (C.T @ K)                     # Schmidt: no gain along the consider directions
        dx = K @ r
        if not np.all(np.isfinite(dx)):
            return self._record(UpdateResult(name, False, nis, dof))

        IKH = _EYE15 - K @ H                          # HOTPATH (A): cached I
        self.P = IKH @ self.P @ IKH.T + K @ V @ K.T    # Joseph, NOT (I-KH)P
        self.P = 0.5 * (self.P + self.P.T)

        dth = dx[ITH].copy()
        self._inject(dx)
        # RESET (Sola eqs. 285-288): G = blkdiag(I6, I - [dtheta/2]_x, I6).
        # Cheap, and it reduces drift; keep it.
        G = _EYE15.copy()                             # HOTPATH (A): cached I
        G[ITH, ITH] = _EYE3 - skew(0.5 * dth)
        self.P = G @ self.P @ G.T
        self.P = 0.5 * (self.P + self.P.T)

        return self._record(UpdateResult(
            name, True, nis, dof, inflate,
            float(np.linalg.norm(dx[IP])), float(np.linalg.norm(dx[IV])),
            float(np.linalg.norm(dth)), innov=r))

    def _correct_aug(self, H, r, V, name, dof, gate, att_gain_scale, bias_gain_scale, consider, Hu):
        """_correct on the state augmented with the ColoredBias states: the same gate, gain scaling, Schmidt consider
        and Joseph form, on the (15 + 3m) covariance [[P, X], [X^T, B]] and H_a = [H, Hu]. ColoredBias.consider: no
        gain on u (a Schmidt consider model of the bias)."""
        cb = self.cb
        n3 = 3 * cb.m
        Hu = np.zeros((H.shape[0], n3)) if Hu is None else np.atleast_2d(np.asarray(Hu, float))
        if not np.all(np.isfinite(Hu)):
            return self._record(UpdateResult(name, False, None, dof))
        Pa = np.block([[self.P, cb.X], [cb.X.T, cb.B]])
        Ha = np.concatenate([H, Hu], axis=1)
        PHt = Pa @ Ha.T
        S = Ha @ PHt + V
        S = 0.5 * (S + S.T)
        try:
            nis = float(r @ np.linalg.solve(S, r))
        except np.linalg.LinAlgError:
            return self._record(UpdateResult(name, False, None, dof))
        if not np.isfinite(nis):
            return self._record(UpdateResult(name, False, None, dof))
        inflate = 1.0
        if gate:
            hard = CHI2_999.get(dof, 16.266)
            soft = CHI2_95.get(dof, 7.815)
            if nis > hard:
                return self._record(UpdateResult(name, False, nis, dof, innov=r))
            if nis > soft:
                inflate = nis / soft
                V = V * inflate
                S = Ha @ PHt + V
                S = 0.5 * (S + S.T)
        try:
            K = np.linalg.solve(S.T, PHt.T).T
        except np.linalg.LinAlgError:
            return self._record(UpdateResult(name, False, nis, dof))
        K = K.copy()
        if att_gain_scale != 1.0:
            K[ITH, :] *= float(att_gain_scale)
        if bias_gain_scale != 1.0:
            K[IAB, :] *= float(bias_gain_scale)
        if consider is not None:
            C = np.zeros((NX + n3, np.asarray(consider).reshape(NX, -1).shape[1]))
            C[:NX] = np.asarray(consider, float).reshape(NX, -1)
            K = K - C @ (C.T @ K)
        if cb.consider:
            K[NX:, :] = 0.0
        dx = K @ r
        if not np.all(np.isfinite(dx)):
            return self._record(UpdateResult(name, False, nis, dof))
        IKH = np.eye(NX + n3) - K @ Ha
        Pa = IKH @ Pa @ IKH.T + K @ V @ K.T
        Pa = 0.5 * (Pa + Pa.T)
        dth = dx[ITH].copy()
        self._inject(dx[:NX])
        cb.u = cb.u + dx[NX:]
        G = _EYE15.copy()
        G[ITH, ITH] = _EYE3 - skew(0.5 * dth)
        P = G @ Pa[:NX, :NX] @ G.T
        self.P = 0.5 * (P + P.T)
        cb.X = G @ Pa[:NX, NX:]
        cb.B = 0.5 * (Pa[NX:, NX:] + Pa[NX:, NX:].T)
        return self._record(UpdateResult(
            name, True, nis, dof, inflate,
            float(np.linalg.norm(dx[IP])), float(np.linalg.norm(dx[IV])),
            float(np.linalg.norm(dth)), innov=r))

    def _inject(self, dx):
        """Sola eq. 283. dtheta is a LOCAL (body) error: q <- q (x) q{dtheta}."""
        self.p = self.p + dx[IP]
        self.v = self.v + dx[IV]
        self.q = quat_normalize(quat_mul(self.q, quat_from_rotvec(dx[ITH])))
        self.ab = self.ab + dx[IAB]
        self.wb = self.wb + dx[IWB]

    # ---------------------------------------------------------- measurements --
    def landmark_H(self, p_L):
        """H and h0 for the body-frame known-landmark measurement (spec SS5.4a).

            h(x)        = R^T (p_L - p)
            dh/d dp     = -R^T
            dh/d dtheta = [h0]_x

        THE `[h0]_x` COUPLING IS THE WHOLE POINT: it is what makes a landmark
        POSITION fix correct the ATTITUDE, i.e. what bounds roll/pitch with no
        gravity reference at all. Do not break it, and do not add an
        attitude-uncertainty term to V that double-counts it (see
        `ekf.ESKF._meas_noise` under EST_ARCH=eskf)."""
        Rm = quat_to_rot(self.q)
        h0 = Rm.T @ (np.asarray(p_L, float) - self.p)
        H = np.zeros((3, NX))
        H[:, IP] = -Rm.T
        H[:, ITH] = skew(h0)
        return H, h0

    def landmark_S(self, p_L, V):
        """Innovation covariance S = H P H^T + V for a landmark sighting. This
        is what an association test should score against -- and under this
        architecture it is statistically meaningful for the first time, because
        P is the covariance of the state that is actually flown."""
        H, _ = self.landmark_H(p_L)
        S = H @ self.P @ H.T + np.atleast_2d(np.asarray(V, float))
        return 0.5 * (S + S.T)

    def update_landmark_body(self, pos_body, p_L, V, cap_us=None,
                             att_gain_scale=None, bias=None):
        """PRIMARY CORRECTION (spec SS5.4a). `pos_body` is the detector's
        body-frame gate centre; `p_L` the landmark's KNOWN (frozen) world
        position; `V` the detector's 3x3 body-frame noise (+ map sigma).

        att_gain_scale (FIX 2): how much this POSITION residual may move the
        attitude state. Defaults to the module-level LM_ATT_COUPLE (0.0 = fully
        decoupled; attitude is anchored by the gate-normal/yaw/at-rest channels).

        `pos_body` may be a callable `f(eskf) -> (3,)`: it is then evaluated
        INSIDE the rewind, at the capture epoch, for a measurement that has to
        be completed from the filter's own state there (gate_hold's two-line
        partial sighting: the camera's position from two image planes and the
        latched landmark, with the attitude of that epoch, not of now).

        bias (gsc-fbgate map states, 2026-11-03; None = off, the code path unchanged): a list of (key, Hb, const), the
        ColoredBias slots this fix also sees through Hb (3 x 3): MapFusion(map_states=True) passes its opening's random-
        constant map-error slot, Hb = R^T Sw (map_fusion.map_sqrt_hv). Each slot is admitted at the capture epoch (as
        update_landmark_body_partial), the prediction gains Hu u, the along-ray gate and the update run on the augmented
        state (_correct's Hu). V is then the fix's white part only (no map term). enable_colored_bias first.
        """
        if not callable(pos_body):
            pos_body = np.asarray(pos_body, float)
        ags = LM_ATT_COUPLE if att_gain_scale is None else float(att_gain_scale)
        if bias is not None and self.cb is None:
            raise RuntimeError("update_landmark_body(bias=...): enable_colored_bias first")

        def _do():
            pb = np.asarray(pos_body(self), float) if callable(pos_body) else pos_body
            H, h0 = self.landmark_H(p_L)
            r = pb - h0
            Vc = np.atleast_2d(np.asarray(V, float))
            if bias is not None:
                for key, _Hb, const in bias:
                    self._cb_admit(key, const=bool(const))
                Hu = self._cb_Hu(bias, 3)
                r = r - Hu @ self.cb.u
                if R5_HONEST_ALONG_GATE:
                    Vc = self._along_gate_V(H, r, Vc, pb, Hu=Hu)
                return self._correct(H, r, Vc, 'landmark', 3, att_gain_scale=ags, Hu=Hu)
            if R5_HONEST_ALONG_GATE:
                Vc = self._along_gate_V(H, r, Vc, pb)
            return self._correct(H, r, Vc, 'landmark', 3,
                                 att_gain_scale=ags)
        return self.apply_at(cap_us, _do)

    def _cb_Hu(self, bias, k):
        """(k x 3m) map of every ColoredBias slot for a measurement that sees the slots in `bias` ((key, Hb, const), all
        admitted): Hb in its slot's columns, zeros elsewhere."""
        cb = self.cb
        Hu = np.zeros((k, 3 * cb.m))
        for key, Hb, _const in bias:
            i = cb.slot(key)
            Hu[:, 3 * i:3 * i + 3] = np.atleast_2d(np.asarray(Hb, float))
        return Hu

    def _along_gate_V(self, H, r, V, pos_body, Hu=None):
        """R5 FIX 2: honest 1-dof chi^2 validation gate on the ALONG-RAY
        (sight-line) component of a landmark innovation. Bar-Shalom & Fortmann
        1988: the validation gate bounds the NORMALISED innovation; an
        over-threshold component is NOT signal to be force-fit (the _correct
        soft-gate's uniform V*=nis/soft does exactly that -- r5vis_4's 62 accepts
        above chi2_95). Here the along-ray scalar r_a = u.r (u = unit sight line,
        the IPPE range-degenerate axis) is gated at 1-dof chi2_95: if
        r_a^2 / S_a > gate, ADD along-ray variance so the along-track innovation
        is admitted only up to its validated size (S_a -> r_a^2/gate) and the
        excess is carried as uncertainty, not injected -- a consider-style partial
        deweight (Brink 2017) on the ONE weak axis, leaving the well-conditioned
        tangential/vertical axes at full optimal gain. Returns V unchanged when
        the along-ray component is already validated (byte-identical to the input
        on that axis). Hu (map states; None = off): the ColoredBias slots' map, S then the augmented one."""
        n = float(np.linalg.norm(pos_body))
        if n < 1e-6:
            return V
        u = np.asarray(pos_body, float) / n
        if Hu is None:
            S = H @ self.P @ H.T + V
        else:
            cb = self.cb
            S = H @ self.P @ H.T + H @ cb.X @ Hu.T + Hu @ cb.X.T @ H.T + Hu @ cb.B @ Hu.T + V
        S_a = float(u @ S @ u)
        if S_a <= 1e-12:
            return V
        r_a = float(u @ np.asarray(r, float))
        nis_a = (r_a * r_a) / S_a
        if nis_a <= R5_ALONG_GATE_CHI2:
            return V
        # target along-ray innovation variance that brings nis_a to the gate.
        target_Sa = (r_a * r_a) / R5_ALONG_GATE_CHI2
        dV = target_Sa - S_a               # > 0: extra along-ray R needed
        return V + np.outer(u, u) * dV

    def landmark_partial(self, pos_body, U, R_sub, p_L, alias_p_L=None, bias=None, full=False):
        """(H_k, r, S, V) of the RANK-k partial landmark measurement (update_landmark_body_partial), at the
        filter's current state, without updating anything (what an association test scores).

            z     = U^T pos_body                    (k,)   the body-frame gate centre projected on the published subspace
            h(x)  = U^T R^T (p_L - p)                      the same projection of the predicted centre
            H_k   = U^T landmark_H(p_L)              (k, 15)
            V     = R_sub (+ the alias spread below)  (k, k)
            S     = H_k P H_k^T + V

        U (3 x k, orthonormal columns, body frame) and R_sub (k x k) are what the publisher measured; nothing
        outside span(U) enters, so an unobserved direction's covariance cannot shrink through this update
        (H_k has no component along it beyond what P itself correlates).

        alias_p_L: the landmarks of a DISCRETE alias the publisher could not resolve (the 9t/9b stack, 2.70 m
        apart): (n, 3) world positions, equally likely. The prediction uses their mean and V gains their spread
        in the k-space, (1/n) sum (d_i d_i^T) with d_i = U^T R^T (p_L_i - mean): a moment-matched mixture. For a
        subspace orthogonal to the stack axis d_i is ~0 and the update is exactly the one either member would
        give, so it never needs to know which member it saw.

        bias (gsc-corrfus; None = off, unchanged): (key, Hb) -- the measurement also sees the ColoredBias states of
        track `key` through Hb (k x 3): the prediction gains Hb u_key and S the bias block with its cross-covariance.
        A track without a slot is scored against the slot's prior (u = 0, cov I, uncorrelated): S + Hb Hb^T.
        full=True also returns Hu, the (k x 3m) map of all slots (zeros if the track has no slot).
        bias may also be a LIST of (key, Hb, const) (gsc-corrsig): the measurement sees several slots at once (a
        row's OU network error and its opening's constant map error); each one without a slot is scored at its prior,
        independent of the others and of the state (+ Hb Hb^T); const is the kind a new slot gets on admission."""
        U = np.asarray(U, float).reshape(3, -1)
        Rm = quat_to_rot(self.q)
        if alias_p_L is not None:
            A = np.atleast_2d(np.asarray(alias_p_L, float))
            p_L = A.mean(axis=0)
        H, h0 = self.landmark_H(p_L)
        Hk = U.T @ H
        r = U.T @ np.asarray(pos_body, float) - U.T @ h0
        V = np.atleast_2d(np.asarray(R_sub, float)).copy()
        if alias_p_L is not None:
            D = (U.T @ Rm.T @ (A - p_L).T)                  # (k, n)
            V = V + (D @ D.T) / A.shape[0]
        V = 0.5 * (V + V.T)
        Hu = None
        if isinstance(bias, list) and self.cb is not None:
            cb = self.cb
            Hu = np.zeros((Hk.shape[0], 3 * cb.m))
            prior = np.zeros((Hk.shape[0], Hk.shape[0]))
            for key, Hb, _const in bias:
                Hb = np.atleast_2d(np.asarray(Hb, float))
                i = cb.slot(key)
                if i is None:
                    prior = prior + Hb @ Hb.T
                else:
                    Hu[:, 3 * i:3 * i + 3] = Hb
            r = r - Hu @ cb.u
            S = (Hk @ self.P @ Hk.T + Hk @ cb.X @ Hu.T + Hu @ cb.X.T @ Hk.T + Hu @ cb.B @ Hu.T + V + prior)
        elif isinstance(bias, list):
            S = Hk @ self.P @ Hk.T + V
        elif bias is not None and self.cb is not None:
            key, Hb = bias
            Hb = np.atleast_2d(np.asarray(Hb, float))
            cb = self.cb
            i = cb.slot(key)
            if i is None:
                S = Hk @ self.P @ Hk.T + V + Hb @ Hb.T
                Hu = np.zeros((Hk.shape[0], 3 * cb.m))
            else:
                Hu = cb.Hfull(key, Hb)
                r = r - Hu @ cb.u
                S = (Hk @ self.P @ Hk.T + Hk @ cb.X @ Hu.T + Hu @ cb.X.T @ Hk.T + Hu @ cb.B @ Hu.T + V)
        else:
            S = Hk @ self.P @ Hk.T + V
        if full:
            return Hk, r, 0.5 * (S + S.T), V, Hu
        return Hk, r, 0.5 * (S + S.T), V

    def stack_consider_basis(self, axis_world):
        """(15 x 3) orthonormal basis of the STACK CHANNEL for a member-unknown stack update (round 3,
        eskf_partial/hypothesis3.md): the world position and velocity along the stack axis a and the accelerometer
        bias along the body-frame axis R^T a (the only bias that drives the height along a). With these as consider
        states (update_landmark_body_partial(consider_axis=a)) an alias update cannot shrink the height uncertainty
        or move the height, by construction."""
        a = np.asarray(axis_world, float).reshape(3)
        a = a / max(float(np.linalg.norm(a)), 1e-12)
        C = np.zeros((NX, 3))
        C[IP, 0] = a
        C[IV, 1] = a
        C[IAB, 2] = quat_to_rot(self.q).T @ a
        return C

    def update_landmark_body_partial(self, pos_body, U, R_sub, p_L, cap_us=None, att_gain_scale=None,
                                     alias_p_L=None, gate_chi2=None, consider_axis=None, bias=None):
        """RANK-k PARTIAL LANDMARK UPDATE (aligned-fallback design, M1; diagnostics/2026-10-25_aligned_fallback_design).

        The fallback's solver observes the gate-relative position only in the subspace its information matrix
        supports (a one-bar view: across the bar, not along it; an unresolved 9t/9b stack: everything but the
        stack's vertical). The publisher sends that subspace, U (3 x k body-frame orthonormal basis, k = 1..3),
        the body-frame centre `pos_body` (only U^T pos_body is used), and R_sub (k x k, already inflated by the
        correlation factor c and kappa). k = 3 with U = I is a full fix weighted by its own covariance.

        Jacobians (landmark_partial): H_k = U^T [ -R^T  [h0]_x ] on (dp, dtheta), zero elsewhere. NIS uses k dof
        and is gated HARD at chi^2_k 99 % (gate_chi2 overrides): no soft inflation, the covariance is the
        solver's own. Joseph form, injection and reset are _correct's. att_gain_scale as update_landmark_body
        (LM_ATT_COUPLE by default), so a partial position residual does not tilt the attitude unless asked.
        The along-ray consider gate (_along_gate_V) is not applied: the NIS gate is the test.
        consider_axis (round 3; None = off): a world axis (the 9t/9b stack axis) whose channel
        (stack_consider_basis) is a set of Schmidt consider states for this update: H, S and the gate keep it, the
        gain along it is zero, so its covariance and state are untouched. For member-unknown stack updates.
        bias (gsc-corrfus; None = off): (key, Hb) -- the row's correlated error part is the ColoredBias states of
        track `key` through Hb (k x 3); R_sub is then its white part only. The track's slot is created (at the
        capture epoch) if it has none, then the update runs on the augmented state (enable_colored_bias first).
        A list of (key, Hb, const) (gsc-corrsig; landmark_partial): every track's slot is admitted, in order.
        Recorded under the name 'landmark_partial' (nis_stats)."""
        if not callable(pos_body):
            pos_body = np.asarray(pos_body, float)
        U = np.asarray(U, float).reshape(3, -1)
        k = int(U.shape[1])
        ags = LM_ATT_COUPLE if att_gain_scale is None else float(att_gain_scale)
        thr = CHI2_99.get(k) if gate_chi2 is None else float(gate_chi2)

        if bias is not None and self.cb is None:
            raise RuntimeError("update_landmark_body_partial(bias=...): enable_colored_bias first")

        def _do():
            pb = np.asarray(pos_body(self), float) if callable(pos_body) else pos_body
            Hu = None
            if bias is None:
                Hk, r, S, V = self.landmark_partial(pb, U, R_sub, p_L, alias_p_L=alias_p_L)
            else:
                if isinstance(bias, list):
                    for key, _Hb, const in bias:
                        self._cb_admit(key, const=bool(const))
                else:
                    self._cb_admit(bias[0])
                Hk, r, S, V, Hu = self.landmark_partial(pb, U, R_sub, p_L, alias_p_L=alias_p_L, bias=bias, full=True)
            if not (np.all(np.isfinite(Hk)) and np.all(np.isfinite(r)) and np.all(np.isfinite(V))):
                return self._record(UpdateResult('landmark_partial', False, None, k))
            try:
                nis = float(r @ np.linalg.solve(S, r))
            except np.linalg.LinAlgError:
                return self._record(UpdateResult('landmark_partial', False, None, k))
            if not np.isfinite(nis) or nis > thr:
                return self._record(UpdateResult('landmark_partial', False, nis if np.isfinite(nis) else None,
                                                 k, innov=r))
            kw = {} if Hu is None else dict(Hu=Hu)          # without bias states: the call as before (the C++ class's signature)
            if consider_axis is None:
                return self._correct(Hk, r, V, 'landmark_partial', k, gate=False, att_gain_scale=ags, **kw)
            return self._correct(Hk, r, V, 'landmark_partial', k, gate=False, att_gain_scale=ags,
                                 consider=self.stack_consider_basis(consider_axis), **kw)
        return self.apply_at(cap_us, _do)

    def update_normal_body(self, n_b, n_L, sigma, cap_us=None):
        """GATE-NORMAL ATTITUDE ANCHOR (spec SS5.4b).

            h(x) = R^T n_L        dh/d dtheta = [h0]_x      dh/d dp = 0

        A coplanar 4-point fit determines a normal only up to SIGN. Choose the
        branch with n_b . h0 > 0; if |n_b . h0| < cos(60 deg) REJECT the
        sighting outright rather than guessing (this is the repo's standing
        angle-to-+-axis rule).

        Rank note: a unit vector carries no information about rotation ABOUT
        itself, so this measurement is 3-vector but rank-2. The KF handles the
        deficiency gracefully because V is full rank. It constrains yaw whenever
        the gate plane is not edge-on. It is NOT a substitute for
        update_landmark_body -- that is what makes roll/pitch observable."""
        n_b = np.asarray(n_b, float)
        n_L = np.asarray(n_L, float)
        nb = float(np.linalg.norm(n_b))
        nl = float(np.linalg.norm(n_L))
        if nb < 1e-9 or nl < 1e-9:
            return self._record(UpdateResult('normal', False, None, 3))
        n_b = n_b / nb
        n_L = n_L / nl

        def _do():
            Rm = quat_to_rot(self.q)
            h0 = Rm.T @ n_L
            d = float(n_b @ h0)
            if abs(d) < 0.5:                      # cos(60 deg)
                return self._record(UpdateResult('normal', False, None, 3))
            y = n_b if d > 0.0 else -n_b
            H = np.zeros((3, NX))
            H[:, ITH] = skew(h0)
            V = np.eye(3) * float(sigma) ** 2
            return self._correct(H, y - h0, V, 'normal', 3)
        return self.apply_at(cap_us, _do)

    def update_position(self, p_meas, R_meas, cap_us=None):
        """Direct world-position update, h(x) = p, dh/d dp = I. This is the
        multi-gate bearing-resection path (`ekf.resect_position`) -- keep it, it
        is range-immune and good."""
        p_meas = np.asarray(p_meas, float)

        def _do():
            H = np.zeros((3, NX))
            H[:, IP] = np.eye(3)
            return self._correct(H, p_meas - self.p, R_meas, 'position', 3)
        return self.apply_at(cap_us, _do)

    def update_velocity(self, v_meas, R_meas, cap_us=None):
        """Direct world-velocity update, h(x) = v.

        SIGN-CONVENTION HAZARD (spec SS5.8, flagged as "a real bug risk"): under
        the drift architecture the same measurement was fed as a DRIFT-velocity
        z = v_odom - v_meas. Here the measurement is the velocity itself and
        the innovation is v_meas - v. Covered by
        test_eskf15.test_velocity_update_sign."""
        v_meas = np.asarray(v_meas, float)

        def _do():
            H = np.zeros((3, NX))
            H[:, IV] = np.eye(3)
            return self._correct(H, v_meas - self.v, R_meas, 'velocity', 3)
        return self.apply_at(cap_us, _do)

    def update_velocity_along(self, u_world, v_along, sigma, cap_us=None):
        """Scalar along-bearing speed (the size-rate channel):
        h(x) = u . v,  dh/d dv = u^T."""
        u = np.asarray(u_world, float).reshape(-1)
        n = float(np.linalg.norm(u))
        if u.shape[0] != 3 or n < 1e-9 or not np.isfinite(v_along):
            return self._record(UpdateResult('vel_along', False, None, 1))
        u = u / n

        def _do():
            H = np.zeros((1, NX))
            H[0, IV] = u
            return self._correct(H, np.array([float(v_along) - float(u @ self.v)]),
                                 np.array([[float(sigma) ** 2]]), 'vel_along', 1)
        return self.apply_at(cap_us, _do)

    def update_drag_body(self, am_body, ky=None, kx=None, sig_y=None, sig_x=None,
                         bias_gain_scale=None, att_gain_scale=None, t_us=None,
                         min_dt=None, quadratic=None, kq=None):
        """ROTOR-DRAG VELOCITY PSEUDO-MEASUREMENT (Faessler 2018 Eq. 2;
        PX4/ECL EKF2 drag fusion).

        The measured body-frame specific force's HORIZONTAL components are pure
        linear rotor drag: `am_body[ax] = -k_ax * (R^T v)_ax + b_a[ax] + noise`
        (the thrust term c e_z has no body-x/y part). So each horizontal axis is a
        SCALAR measurement `z = am_body[ax]` with

            h(x)         = -k * (R^T v)_ax + b_a[ax]
            dh/d dv      = -k * R[:, ax]                (col ax of R = row ax of R^T)
            dh/d dtheta  = -k * skew(v_body)[ax, :]     (local body error, exact)
            dh/d db_a    = e_ax                          (bias enters the meas 1:1)

        The bias entry is why the accel-bias state is DECOUPLED by default
        (bias_gain_scale=0): drag and accel-bias-xy share the identical signature
        and are unobservable from drag alone (the AccelBiasKF singular family). The
        bias term is KEPT in H so S carries its uncertainty (honest gating); only
        its GAIN row is zeroed. Attitude coupling is physically real (R^T v depends
        on R) and weak, so it stays at full gain (att_gain_scale=1) by default.

        `am_body` is the SAME mounted specific force fed to predict() (estimator
        body frame B). Fuses only axes with a non-zero coefficient; the along-track
        (x) axis defaults to k=0 (unusable fit -- see DRAG_KX) so only body-y fuses.

        RUNG 4: `quadratic`
        (default DRAG_QUADRATIC=0) swaps the fixed linear coefficient for the
        speed-dependent isotropic form k_eff(v) = kq * ||v_h|| (`kq`, default
        DRAG_KQ=0.035/m) -- see `drag_H`. The per-axis enable gate (kx/ky
        non-zero) is UNCHANGED: it still decides which axes fuse (body-x off by
        default, DRAG_KX=0); only the COEFFICIENT VALUE used once an axis is
        enabled switches from the fixed k to k_eff(v). Bias/attitude Schmidt-
        decoupling is identical in both paths (same `_correct` call below).
        quadratic=0 is the literal pre-existing call (byte-identical).
        Returns a list of UpdateResult (one per fused axis)."""
        ky = DRAG_KY if ky is None else float(ky)
        kx = DRAG_KX if kx is None else float(kx)
        sig_y = DRAG_SIG_Y if sig_y is None else float(sig_y)
        sig_x = DRAG_SIG_X if sig_x is None else float(sig_x)
        bgs = DRAG_BIAS_COUPLE if bias_gain_scale is None else float(bias_gain_scale)
        ags = DRAG_ATT_COUPLE if att_gain_scale is None else float(att_gain_scale)
        mdt = DRAG_MIN_DT if min_dt is None else float(min_dt)
        quad = DRAG_QUADRATIC if quadratic is None else bool(quadratic)
        kq = DRAG_KQ if kq is None else float(kq)

        am = np.asarray(am_body, float).reshape(-1)
        if am.shape[0] != 3 or not np.all(np.isfinite(am)):
            return []
        # optional decimation (avoid over-counting correlated model error)
        if mdt > 0 and t_us is not None:
            last = getattr(self, '_last_drag_us', None)
            if last is not None and (float(t_us) - last) < mdt * 1e6:
                return []
            self._last_drag_us = float(t_us)

        results = []
        for ax, (k, sig) in enumerate(((kx, sig_x), (ky, sig_y))):
            if abs(k) < 1e-9:
                continue
            if quad:
                H, h = self.drag_H(ax, k, quadratic=True, kq=kq)
            else:
                H, h = self.drag_H(ax, k)
            innov = float(am[ax] - h)
            res = self._correct(H, np.array([innov]), np.array([[sig ** 2]]),
                                f'drag_{"xy"[ax]}', 1,
                                att_gain_scale=ags, bias_gain_scale=bgs)
            results.append(res)
        return results

    def drag_H(self, ax, k, quadratic=False, kq=None):
        """H (1xNX) and h for the scalar rotor-drag measurement on horizontal
        body axis `ax` (0=x, 1=y).

        LINEAR path (quadratic=False, the pre-rung-4 default, byte-identical):
            h(x)        = -k (R^T v)_ax + b_a[ax]
            dh/d dv     = -k R[:, ax]              (R[:,ax] = row ax of R^T)
            dh/d dtheta = -k skew(v_body)[ax, :]   (local body error, exact)
            dh/d db_a   = e_ax
        (Faessler 2018 Eq. 2 horizontal specific force; see update_drag_body.)

        QUADRATIC path (quadratic=True, the design notes SS3.1): the fixed `k`
        argument only gates axis enablement (see update_drag_body); the
        coefficient actually applied is the isotropic speed-dependent
        k_eff(v) = kq * s, s = ||v_h|| = ||[v_bx, v_by]|| (in-plane body speed):
            h_ax        = -kq * s * v_body[ax] + b_a[ax]
            dh/d dv     = -kq * ( s * R[:,ax] + (v_body[ax]/s) * R @ [v_bx,v_by,0]^T )
            dh/d dtheta = -kq * ( s * skew(v_body)[ax,:]
                                   + (v_body[ax]/s) * [v_bx,v_by,0] @ skew(v_body) )
            dh/d db_a   = e_ax
        Product-rule derivative of h wrt v_body (which itself is linear in dv,
        dtheta through R^T v -- same chain as the linear path) treating
        k_eff(v_body) as a function of v_body. At s < DRAG_QUAD_VMIN (near
        hover, in-plane speed ~0) the 1/s term is singular and carries no
        usable drag signal anyway, so the update degrades SAFELY to the
        bias-only passthrough h = b_a[ax] with the drag-sensitive (dv, dtheta)
        rows zeroed -- no blow-up, and `_correct`'s NIS gate still applies."""
        R = quat_to_rot(self.q)
        v_body = R.T @ self.v
        if not quadratic:
            h = -k * v_body[ax] + self.ab[ax]
            H = np.zeros((1, NX))
            H[0, IV] = -k * R[:, ax]
            H[0, ITH] = -k * skew(v_body)[ax, :]
            H[0, IAB.start + ax] = 1.0
            return H, h

        kq = DRAG_KQ if kq is None else float(kq)
        vb_xy = v_body[:2]
        s = float(math.hypot(vb_xy[0], vb_xy[1]))
        H = np.zeros((1, NX))
        H[0, IAB.start + ax] = 1.0
        if s < DRAG_QUAD_VMIN:
            # Degenerate near-hover case: k_eff*v_body ~ (kq*s)*v_body -> 0 as
            # s -> 0 (h itself is well-behaved), but d(k_eff)/dv ~ 1/s blows up.
            # No usable drag signal at this speed regardless, so fall back to
            # the bias-only passthrough with dv/dtheta rows left at zero.
            h = self.ab[ax]
            return H, h
        h = -kq * s * v_body[ax] + self.ab[ax]
        vb3 = np.array([vb_xy[0], vb_xy[1], 0.0])
        Rvb3 = R @ vb3
        H[0, IV] = -kq * (s * R[:, ax] + (v_body[ax] / s) * Rvb3)
        sk = skew(v_body)
        H[0, ITH] = -kq * (s * sk[ax, :] + (v_body[ax] / s) * (vb3 @ sk))
        return H, h

    def thrust_c(self, throttle, dt=None):
        """Calibrated thrust specific-force magnitude c = A0 + A1*thr_lag, with
        throttle low-passed by the actuator lag tau_a (1st-order; V4 chirp / V5
        order-test). thr_lag is advanced by `dt` on every call (so it stays
        accurate even when the fusion itself is decimated). Returns c>=0 or None
        if throttle is unusable."""
        if throttle is None or not np.isfinite(float(throttle)):
            return None
        thr = float(throttle)
        prev = getattr(self, '_mf_thr_lag', None)
        if prev is None:
            self._mf_thr_lag = thr
        elif dt is not None and np.isfinite(dt) and dt > 0.0 and MODEL_TAU_A > 0.0:
            alpha = 1.0 - math.exp(-float(dt) / MODEL_TAU_A)
            self._mf_thr_lag = prev + alpha * (thr - prev)
        else:
            self._mf_thr_lag = thr
        return MODEL_A0 + MODEL_A1 * self._mf_thr_lag

    def update_model_fuse(self, am_body, throttle, dt=None, t_us=None,
                          fuse_z=None, sig_x=None, sig_y=None, sig_z=None,
                          kq=None, dz=None, du_x=None, du_y=None,
                          att_gain_scale=None, bias_gain_scale=None, min_dt=None):
        """FULL v5 MODEL-AS-MEASUREMENT fusion (RUNG 5; the design notes).

        The mounted body specific force `am_body` (the SAME vector fed to
        predict) is fused on ALL THREE body axes against the calibrated v5 model
            a_m_x = c*du_x - k_q*||v_h||*v_bx + b_ax
            a_m_y = c*du_y - k_q*||v_h||*v_by + b_ay
            a_m_z = -c      - d_z*v_bz        + b_az
        c = thrust_c(throttle,dt) is a KNOWN feedforward, so after removing c*du
        (x,y) and -c (z) the state-dependent residual is EXACTLY drag_H's: the
        horizontal axes reuse the quadratic drag_H (isotropic k_q), the vertical
        reuses the LINEAR drag_H on axis 2 (coefficient d_z). This is the strict
        superset of update_drag_body that adds the along-track (body-x) velocity
        observability the fore-aft mirror needs.

        Colored-noise honesty (operator law): the fusion is DECIMATED to
        `min_dt`~tau (MODEL_FUSE_DT) so successive fusions are ~white and the
        measured per-axis sigma is an honest white R at that rate; thr_lag still
        advances every call. accel-bias Schmidt-decoupled (bias_gain_scale=0);
        attitude coupling kept (real+weak). Returns a list of UpdateResult."""
        fz = MODEL_FUSE_Z if fuse_z is None else bool(fuse_z)
        sx = MODEL_SIG_X if sig_x is None else float(sig_x)
        sy = MODEL_SIG_Y if sig_y is None else float(sig_y)
        sz = MODEL_SIG_Z if sig_z is None else float(sig_z)
        kqv = MODEL_KQ if kq is None else float(kq)
        dzv = MODEL_DZ if dz is None else float(dz)
        dux = MODEL_DU_X if du_x is None else float(du_x)
        duy = MODEL_DU_Y if du_y is None else float(du_y)
        ags = MODEL_ATT_COUPLE if att_gain_scale is None else float(att_gain_scale)
        bgs = MODEL_BIAS_COUPLE if bias_gain_scale is None else float(bias_gain_scale)
        mdt = MODEL_FUSE_DT if min_dt is None else float(min_dt)

        am = np.asarray(am_body, float).reshape(-1)
        # ALWAYS advance the actuator-lag state (even when we won't fuse this
        # tick), so c is accurate at the next fusion.
        c = self.thrust_c(throttle, dt)
        if am.shape[0] != 3 or not np.all(np.isfinite(am)) or c is None:
            return []
        # Decimation to ~tau (colored-noise honesty). thr_lag already advanced.
        if mdt > 0 and t_us is not None:
            last = getattr(self, '_last_mf_us', None)
            if last is not None and (float(t_us) - last) < mdt * 1e6:
                return []
            self._last_mf_us = float(t_us)

        results = []
        # body-x, body-y: quadratic drag_H + thrust-tilt feedforward c*du.
        for ax, (ff, sig) in enumerate(((c * dux, sx), (c * duy, sy))):
            H, h = self.drag_H(ax, 1.0, quadratic=True, kq=kqv)
            innov = float((am[ax] - ff) - h)
            results.append(self._correct(
                H, np.array([innov]), np.array([[sig ** 2]]),
                f'mf_{"xy"[ax]}', 1, att_gain_scale=ags, bias_gain_scale=bgs))
        # body-z: linear drag_H on axis 2 (coeff d_z) + thrust feedforward -c.
        if fz:
            H, h = self.drag_H(2, dzv)          # linear path, exact for ax=2
            innov = float((am[2] + c) - h)      # a_m_z = -c + h  =>  innov = am_z + c - h
            results.append(self._correct(
                H, np.array([innov]), np.array([[sz ** 2]]),
                'mf_z', 1, att_gain_scale=ags, bias_gain_scale=bgs))
        return results

    def yaw_H(self):
        """d psi / d dtheta for the LOCAL body error, EXACT (not the
        small-angle e3^T approximation). From the ZYX body-rate -> euler-rate
        map, psi_dot = (sin(phi) w_y + cos(phi) w_z)/cos(theta); a local
        perturbation dtheta is a body rotation, so

            d psi = [0, sin(phi)/cos(theta), cos(phi)/cos(theta)] . dtheta

        The spec permits the e3^T approximation below ~20 deg roll and asks for
        the full Jacobian above it; this is the full one, used always."""
        roll, pitch, _ = quat_to_euler(self.q)
        cp = math.cos(pitch)
        if abs(cp) < 1e-6:
            return None
        return np.array([0.0, math.sin(roll) / cp, math.cos(roll) / cp])

    def update_yaw(self, psi_meas, sigma, cap_us=None):
        """Scalar absolute-yaw measurement (the two-landmark yaw channel)."""
        def _do():
            j = self.yaw_H()
            if j is None:
                return self._record(UpdateResult('yaw', False, None, 1))
            H = np.zeros((1, NX))
            H[0, ITH] = j
            psi = quat_to_euler(self.q)[2]
            r = math.atan2(math.sin(float(psi_meas) - psi),
                           math.cos(float(psi_meas) - psi))     # wrapped
            return self._correct(H, np.array([r]),
                                 np.array([[float(sigma) ** 2]]), 'yaw', 1)
        return self.apply_at(cap_us, _do)

    # ------------------------------------------------- at-rest ZUPT/levelling --
    def _update_rest_state(self, a_m, w_m, dt):
        """Track the sustained at-rest condition (spec SS5.4c gate)."""
        ok = (float(np.linalg.norm(w_m)) < REST_W
              and abs(float(np.linalg.norm(a_m * self.accel_scale)) - float(self.g_ned[2])) < REST_A)
        if not ok:
            self._rest_since = None
            self.at_rest = False
            return
        self._rest_since = (0.0 if self._rest_since is None
                            else self._rest_since) + dt
        self.at_rest = self._rest_since >= REST_HOLD_S

    def update_at_rest(self, a_m, w_m, throttle=None):
        """ZUPT + levelling + gyro-bias update (spec SS5.4c).

        >>> THIS IS THE ONLY PLACE A GRAVITY-REFERENCED ATTITUDE CORRECTION IS
        >>> PERMITTED. <<<  In flight the specific force is dominated by THRUST,
        not gravity, and applying a gravity update there is the ATT_GRAV_GAIN
        positive-feedback trap this repo has already live-falsified. The path is
        therefore made UNREACHABLE once `self.armed` is True -- asserted by
        test_eskf15.test_no_gravity_update_in_flight, and it returns False
        rather than raising so a mis-wire degrades to "no update", never to a
        crash mid-flight.

        Returns True if the updates ran."""
        if self.armed:
            return False
        if throttle is not None and float(throttle) >= 0.05:
            return False
        if not self.at_rest:
            return False
        a_m = np.asarray(a_m, float) * self.accel_scale
        w_m = np.asarray(w_m, float)
        self._apply_rest(a_m, w_m)
        self._mark_pad(('rest', a_m.copy(), w_m.copy()))
        return True

    def _apply_rest(self, a_m, w_m):
        """update_at_rest's three corrections, ungated (a_m already accel-scaled); also
        what a replay re-applies (_rewind_end)."""
        # ZUPT: y = 0, h = v
        H = np.zeros((3, NX)); H[:, IV] = np.eye(3)
        self._correct(H, -self.v, np.eye(3) * SIGMA_ZUPT ** 2, 'zupt', 3)

        # Levelling: y = a_m, h = R^T(-g), dh/d dtheta = [h0]_x
        Rm = quat_to_rot(self.q)
        h0 = Rm.T @ (-self.g_ned)
        H = np.zeros((3, NX)); H[:, ITH] = skew(h0)
        self._correct(H, a_m - h0, np.eye(3) * SIGMA_LVL ** 2, 'level', 3)

        # Gyro bias: y = w_m, h = w_b
        H = np.zeros((3, NX)); H[:, IWB] = np.eye(3)
        self._correct(H, w_m - self.wb, np.eye(3) * SIGMA_GB ** 2, 'gyrobias', 3)

    def update_zupt(self, sigma=None):
        """The zero-velocity update ALONE -- no levelling, no gyro-bias -- for the pad with
        the motors running: armed on the FC, throttle up to the liftoff value, not yet
        lifted. The drone is stationary there by construction, whatever the throttle
        (the pad carries what the rotors do not), but the vibration defeats the rest
        detector, so update_at_rest never runs and v free-integrates the rectified
        specific force: run 0023 (2026-09-18) carried vz -0.25 m/s at liftoff after 8 s
        armed on the pad. The levelling is what is NOT safe under that vibration; v = 0 is
        a fact, so it is applied ungated (the drifted v would fail the chi-square gate).
        The cross-covariance lets the accel-bias state absorb the motors-on bias, which
        is nearer the flight condition than the motors-off seed. The caller decides when
        the drone is on the pad (start_sequence: ARMED_IDLE and RAMP, off from TAKEOFF);
        unreachable once armed (lifted). Returns True if it ran."""
        if self.armed:
            return False
        s = SIGMA_ZUPT if sigma is None else float(sigma)
        self._apply_zupt(s)
        self._mark_pad(('zupt', s))
        return True

    def _apply_zupt(self, s):
        H = np.zeros((3, NX)); H[:, IV] = np.eye(3)
        self._correct(H, -self.v, np.eye(3) * s ** 2, 'zupt', 3, gate=False)

    def update_level_fc(self, roll, pitch, sigma=None, cap_us=None):
        """The FC's roll/pitch (FRD, rad; Betaflight's complementary filter) as a
        gravity-direction measurement in flight -- the attitude reference the
        filter otherwise has none of once armed (only the gate normals and the
        position fixes' coupling, METHOD 4.3).

            y    = R_fc^T e_down = [-sin(pitch), sin(roll) cos(pitch), cos(roll) cos(pitch)]
            h(x) = R^T e_down,   dh/d dtheta = [h0]_x   (rank 2: nothing about yaw)

        Not at rest (update_at_rest owns the pad, at 0.05 m/s^2), decimated to
        LEVEL_FC_MIN_DT because the FC's own filter lags and its error is coloured.
        Returns the UpdateResult, or None when skipped."""
        if self.at_rest:
            return None
        if cap_us is not None:
            last = getattr(self, '_last_lvl_us', None)
            if last is not None and (int(cap_us) - last) * 1e-6 < LEVEL_FC_MIN_DT:
                return None
            self._last_lvl_us = int(cap_us)
        sig = math.sin(math.radians(LEVEL_FC_SIGMA_DEG)) if sigma is None else float(sigma)
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        y = np.array([-sp, sr * cp, cr * cp])

        def _do():
            r = self._apply_level_fc(y, sig)
            if r.accepted:
                self._mark_pad(('level_fc', y.copy(), sig))   # a later fix's rewind replays it
            return r
        return self.apply_at(cap_us, _do)

    def _apply_level_fc(self, y, sig):
        """update_level_fc's correction, ungated by rate; also what a replay re-applies."""
        h0 = quat_to_rot(self.q).T @ np.array([0.0, 0.0, 1.0])
        H = np.zeros((3, NX)); H[:, ITH] = skew(h0)
        return self._correct(H, y - h0, np.eye(3) * sig * sig, 'level_fc', 2)

    def set_armed(self, armed=True):
        """Latch the flight state. Once armed, the levelling path is closed.

        GATE-0 FIX v2b: on the at-rest->armed transition, RE-INFLATE the accel-bias-z
        prior variance (SIGMA_AB0_Z_SCALE). The pre-arm ZUPT/level updates pin baz to
        the at-rest gravity residual (~0); the in-flight thrust-scale vertical
        specific-force error is a distinct, larger uncertainty, so re-opening the
        bias-z variance here lets the first in-flight gate-elevation fixes drive baz
        quickly. Scale 1.0 = no-op (byte-identical). Only ever raises the variance
        (never lowers a larger one). z-index in IAB is 11 (IAB=slice(9,12))."""
        was_armed = self.armed
        self.armed = bool(armed)
        if armed and not was_armed:
            # R5 FIX 1: anchor the triangulation-baseline reference at arm. The
            # ESKF re-seeds p at arm-reseed, so ||p - _arm_p|| is the camera
            # translation (parallax baseline) accrued since launch.
            self._arm_p = self.p.copy()
            self._arm_us = self.t_us
            self._launch_relief_done = False
        if armed and not was_armed and self.sigma_ab0_z_scale != 1.0:
            # The inflation must live in the rewind buffer too: a fix captured
            # before this epoch restores an older snapshot and re-propagates
            # through it, and until 2026-09-18 that silently undid the
            # inflation on the first frame after liftoff (every flight: frames
            # are stamped 30-70 ms before they are fused). So the anchor
            # snapshot is written back here and _rewind_end re-applies it when
            # a replay passes the arm epoch.
            self._abz_inflate_us = self.t_us
            self._inflate_abz()

    def _inflate_abz(self):
        """Re-open the accel-bias-z prior to (SIGMA_AB0 * scale)^2 -- only ever
        raises it -- and write it into the buffered snapshot of this epoch."""
        target = (SIGMA_AB0 * float(self.sigma_ab0_z_scale)) ** 2
        zi = IAB.start + 2
        if self.P[zi, zi] < target:
            # zero the cross-covariances of the reset bias-z state (a fresh
            # prior is uncorrelated) then set its variance -- keeps P PSD.
            self.P[zi, :] = 0.0
            self.P[:, zi] = 0.0
            self.P[zi, zi] = target
            self.P = 0.5 * (self.P + self.P.T)
            self._cb_zero_rows([zi])
        if self._buf and self._buf[-1]['t_us'] == self.t_us:
            self._buf[-1]['P'] = self.P.copy()
            if self.cb is not None:
                self._buf[-1]['cb'] = self.cb.copy()

    def cov_is_healthy(self, tol=-1e-9):
        """Symmetric and positive-semidefinite."""
        if not np.all(np.isfinite(self.P)):
            return False
        if float(np.max(np.abs(self.P - self.P.T))) > 1e-9 * max(
                1.0, float(np.max(np.abs(self.P)))):
            return False
        w = np.linalg.eigvalsh(0.5 * (self.P + self.P.T))
        return bool(np.min(w) >= tol)

    def sigma(self):
        """Per-state 1-sigma, in state order."""
        return np.sqrt(np.clip(np.diag(self.P), 0.0, None))


def _right_jacobian(phi):
    """SO(3) right Jacobian J_r(phi): d/d(d) Exp(phi + d) = Exp(phi) Exp(J_r d).
    Used for the exact [dtheta, dw_b] and half-step blocks of F_x."""
    phi = np.asarray(phi, float)
    a = float(np.linalg.norm(phi))
    K = skew(phi)
    if a < 1e-7:
        return _EYE3 - 0.5 * K + (1.0 / 6.0) * (K @ K)
    return (_EYE3
            - ((1.0 - math.cos(a)) / (a * a)) * K
            + ((a - math.sin(a)) / (a ** 3)) * (K @ K))


def _log_so3(Rm):
    """SO(3) logarithm -> rotation vector (rad)."""
    Rm = np.asarray(Rm, float)
    c = float(np.clip((np.trace(Rm) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0],
                         Rm[1, 0] - Rm[0, 1]]) * 0.5
    if abs(math.pi - ang) < 1e-6:
        # near-pi branch: use the symmetric part
        A = 0.5 * (Rm + np.eye(3))
        v = np.sqrt(np.clip(np.diag(A), 0.0, None))
        k = int(np.argmax(v))
        if v[k] < 1e-9:
            return np.zeros(3)
        axis = A[:, k] / v[k]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        return axis * ang
    s = math.sin(ang)
    return (ang / (2.0 * s)) * np.array([Rm[2, 1] - Rm[1, 2],
                                         Rm[0, 2] - Rm[2, 0],
                                         Rm[1, 0] - Rm[0, 1]])


def _rate_limit_to_zero(vec, step):
    """Move `vec` toward 0 by at most `step` in Euclidean norm."""
    n = float(np.linalg.norm(vec))
    if n <= step or n < 1e-12:
        return np.zeros_like(vec)
    return vec * (1.0 - step / n)


class ExposedSlew:
    """FIX 3 (activation fix #3): a rate-limited follower of the ESKF's flown
    state, for the CONTROLLER-EXPOSED pose ONLY.

    The filter keeps Sola's exact injection+reset internally (it stays
    consistent -- NIS/NEES/P4.7 are measured on it). What the geometric
    controller reads is instead `filter_state + offset`, where `offset` absorbs
    each vision correction's discontinuity and then decays to zero at a bounded
    rate. So a fix reaches the controller as a bounded ramp, never a step.

        exposed = filter + off ;   off decays to 0 at a capped rate each tick.

    On a correction the filter jumps by `d`; to keep `exposed` continuous we set
    off -= d (so exposed is unchanged at that instant), then bleed off toward 0.
    Between corrections the filter and the exposed pose move together on the same
    IMU integration (off is constant across a predict step), so dead-reckoning is
    followed EXACTLY -- only the correction steps are slewed.

    Pattern: PX4 ECL EKF2 "output predictor" (delayed-horizon filter + bounded
    complementary feedback to a separately-carried output state); the repo's own
    deleted FIXB/FIXC followers are the same idea on the drift KF.
    """
    __slots__ = ('v_cap', 'a_cap', 'w_cap', 'enabled',
                 'off_p', 'off_v', 'off_rv')

    def __init__(self, v_cap=2.5, a_cap=5.0, w_cap=1.5, enabled=True):
        self.v_cap = float(v_cap)      # m/s   position-offset bleed cap
        self.a_cap = float(a_cap)      # m/s^2 velocity-offset bleed cap
        self.w_cap = float(w_cap)      # rad/s attitude-offset bleed cap
        self.enabled = bool(enabled)
        self.reset()

    def reset(self):
        self.off_p = np.zeros(3)
        self.off_v = np.zeros(3)
        self.off_rv = np.zeros(3)      # body-local rotvec: q_exp = q (x) Exp(off_rv)

    def capture(self, dp, dv, dq_rotvec):
        """Absorb a filter jump (dp, dv world; dq_rotvec body-local) so the
        exposed pose is momentarily unchanged."""
        self.off_p = self.off_p - np.asarray(dp, float)
        self.off_v = self.off_v - np.asarray(dv, float)
        self.off_rv = self.off_rv - np.asarray(dq_rotvec, float)

    def decay(self, dt):
        """Bleed every offset toward 0 at its capped rate (one predict tick)."""
        dt = float(dt)
        if dt <= 0.0:
            return
        self.off_p = _rate_limit_to_zero(self.off_p, self.v_cap * dt)
        self.off_v = _rate_limit_to_zero(self.off_v, self.a_cap * dt)
        self.off_rv = _rate_limit_to_zero(self.off_rv, self.w_cap * dt)

    def expose(self, p, v, q):
        """Return the slewed (p, v, q) the controller should consume."""
        p = np.asarray(p, float) + self.off_p
        v = np.asarray(v, float) + self.off_v
        q = quat_normalize(quat_mul(np.asarray(q, float),
                                    quat_from_rotvec(self.off_rv)))
        return p, v, q

    def offset_norms(self):
        return (float(np.linalg.norm(self.off_p)),
                float(np.linalg.norm(self.off_v)),
                float(np.linalg.norm(self.off_rv)))


def geodesic_angle(R_a, R_b):
    """Geodesic rotation angle between two attitudes, in DEGREES.

    Spec RULE F2: attitude error is scored as arccos((tr(R_a^T R_b)-1)/2), NOT
    as per-euler-channel errors -- per-channel comparison at high roll is
    gimbal-coupled and is precisely what made the *_c / *_e question look
    unresolvable."""
    M = np.asarray(R_a, float).T @ np.asarray(R_b, float)
    c = float(np.clip((np.trace(M) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(c))


# --------------------------------------------------------------------------- #
# NATIVE SWITCH. the ESKF15_NATIVE parameter (true) makes ESKF15 the C++-backed drop-in built by
# eskf15_native.py (native/eskf; `native/build.sh eskf` compiles it for this
# Python). ESKF15Py is always the class above, the reference. Default 0: the
# module is exactly the above.
# --------------------------------------------------------------------------- #
class PythonESKF15(ESKF15Base):
    """The reference filter: every method above, numerics included, in Python."""

    BACKEND = "python"


ESKF15Py = PythonESKF15
NATIVE = params.get('ESKF15_NATIVE')
ESKF15 = PythonESKF15
NativeESKF15 = None
NATIVE_FULL = params.get('ESKF15_NATIVE_FULL')
if NATIVE:
    import sys as _sys
    from eskf15_native import make_native_class as _make_native_class
    NativeESKF15 = _make_native_class(_sys.modules[__name__])
    ESKF15 = NativeESKF15
    if NATIVE_FULL:
        # stage 2a of the C++ port: the orchestration in C++ too (eskf15_native.make_full_class)
        from eskf15_native import make_full_class as _make_full_class
        ESKF15 = _make_full_class(_sys.modules[__name__], NativeESKF15)


def make_estimator(backend="auto"):
    """The filter class for `backend`: 'python', 'native', or 'auto' (what
    ESKF15_NATIVE asked for). Raises on an unknown name, and on 'native' when
    the C++ module is not built -- rather than falling back silently.

    The import-time switch above stays because it is not optional: the C++ class
    is a SUBCLASS of ESKF15Base, and building it needs this module finished. What
    the switch decides is which classes exist, not which one a caller gets.
    """
    if backend not in ("auto", "python", "native"):
        raise ValueError(f"unknown estimator backend {backend!r}; "
                         f"known: auto, python, native")
    if backend == "python":
        return PythonESKF15
    if backend == "native":
        global NativeESKF15
        if NativeESKF15 is None:
            # Built on demand, so a caller can ask for the C++ backend without
            # having set ESKF15_NATIVE before this module was imported. The
            # import stays lazy: eskf15_native must not load when nobody asked
            # (test_default_is_the_reference).
            import sys as _sys
            from eskf15_native import make_native_class as _mk
            NativeESKF15 = _mk(_sys.modules[__name__])
        return NativeESKF15
    return ESKF15
