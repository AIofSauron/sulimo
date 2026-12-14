---
description: Mathematical formulation and derivations for Sulimo's 15-state Error-State Kalman Filter (ESKF), exact discrete IMU Jacobians, hierarchical OOSM rewind, view-correlated gate-map fusion, GSC partial updates, and Schmidt consider covariance.
---

# State Estimation & Gate-Map Fusion Mathematics

!!! abstract "At a Glance"
    - **Scope:** Complete mathematical formulation and derivations of Sulimo's monocular-inertial state estimator (`eskf15`) and gate-map fusion (`MapFusion`), verified line-by-line against `native/eskf/` and `native/gsc/`.
    - **C++ implementation:** `native/eskf/{eskf15_core,eskf15_orch,estimator,map_fusion,fusion_host}.{hpp,cpp}` and `native/gsc/{gsc_solver,gsc_decide,gsc_chain}.cpp`.
    - **Companion pages:** [Estimation Overview](estimation.md) · [Control & Trajectory Mathematics](control-math.md) · [Timing & Latency](timing.md) · [Glossary & Notation](../glossary.md).

```mermaid
flowchart LR
    IMU["Betaflight IMU<br/>(200+ Hz FRD)"] --> PRED["Midpoint + Bortz<br/>Strapdown Predict"]
    PRED --> RING["Snapshot Ring Buffer<br/>(1.2 s horizon)"]
    CAM["ml_gsc / vision<br/>Sightings at t_cap"] --> OOSM["Hierarchical OOSM<br/>Rewind &amp; Replay<br/>(0.15 s multi-detector)"]
    RING <--> OOSM
    MAP["SHA-256 Gate Map<br/>(NED centers &amp; axes)"] --> ASSOC["Joint Compatibility<br/>Data Association<br/>(Mahalanobis + Normal)"]
    OOSM --> ASSOC
    ASSOC --> CORR["ESKF Correct<br/>(View-Corr, R5 Ray,<br/>GSC Subspace, Schmidt,<br/>Joseph Form + Reset)"]
    CORR --> RING
    RING --> OUT["/est/state<br/>(p, v, q, P)"]
```

---

## 1. State, Error-State & Augmented Manifold Definitions (`eskf15_core`)

![World NED, Body FRD, and Camera Lever Arm Extrinsics](../assets/math_frames_camera_tilt.svg)

### 1.1 Nominal, Error, and Colored-Bias States

Sulimo estimates a **16-DOF nominal state** $\mathbf{x}$ (`eskf15_core.hpp:42-43, 277`) paired with a **15-dimensional tangent-space error state** $\delta\mathbf{x} \in \mathbb{R}^{15}$:

$$
\mathbf{x} = \begin{bmatrix} \mathbf{p}^w \\ \mathbf{v}^w \\ \mathbf{q}_{wb} \\ \mathbf{a}_b \\ \mathbf{w}_b \end{bmatrix} \in \mathbb{R}^3 \times \mathbb{R}^3 \times S^3 \times \mathbb{R}^3 \times \mathbb{R}^3, \qquad
\delta\mathbf{x} = \begin{bmatrix} \delta\mathbf{p} \\ \delta\mathbf{v} \\ \delta\boldsymbol{\theta} \\ \delta\mathbf{a}_b \\ \delta\mathbf{w}_b \end{bmatrix} \in \mathbb{R}^{15}.
$$

- $\mathbf{p}^w, \mathbf{v}^w \in \mathbb{R}^3$: Position and velocity in world NED ($\mathrm{m}$, $\mathrm{m/s}$).
- $\mathbf{q}_{wb} = [q_w, q_x, q_y, q_z]^T \in S^3$: Unit Hamilton quaternion rotating **body FRD $\to$ world NED**, with rotation matrix $R = R(\mathbf{q}_{wb}) \in SO(3)$.
- $\mathbf{a}_b \in \mathbb{R}^3$, $\mathbf{w}_b \in \mathbb{R}^3$: Body-frame accelerometer ($\mathrm{m/s^2}$) and gyroscope ($\mathrm{rad/s}$) biases. Gravity $\mathbf{g}_{\mathrm{NED}} = [0, 0, +g]^T$ is held constant (calibrated from rest on the pad).
- **Optional `ColoredBias` Augmentation (`eskf15_core.hpp:164-190`):** Up to $m$ active 3D unit-variance latent bias slots $\mathbf{u} \in \mathbb{R}^{3m}$ (per-track Ornstein–Uhlenbeck states for temporally correlated GSC partial updates, and/or per-gate random-constant map-error states) expand the joint covariance to:

$$
P_{\mathrm{aug}} = \begin{bmatrix} P & X \\ X^T & B \end{bmatrix} \in \mathbb{R}^{(15+3m)\times(15+3m)}, \qquad X = \operatorname{cov}(\delta\mathbf{x}, \mathbf{u}), \qquad B = \operatorname{cov}(\mathbf{u}).
$$

### 1.2 Right-Multiplied Local Perturbation & $SO(3)$ Right Jacobian

Following Solà (2017, §§5–6), attitude error $\delta\boldsymbol{\theta} \in \mathbb{R}^3$ is defined as a **right-multiplied local (body-frame) perturbation** (`eskf15_core.cpp:167-196, 1137`):

$$
\mathbf{q}_{\mathrm{true}} = \mathbf{q} \otimes \operatorname{Exp}(\delta\boldsymbol{\theta}) \iff R_{\mathrm{true}} = R(\mathbf{q})\exp([\delta\boldsymbol{\theta}]_\times) \approx R\,(I_3 + [\delta\boldsymbol{\theta}]_\times),
$$

where the exponential map $\operatorname{Exp} : \mathbb{R}^3 \to S^3$ and closed-form $SO(3)$ right Jacobian $J_r(\boldsymbol{\phi})$ (with $K = [\boldsymbol{\phi}]_\times$, $a = \|\boldsymbol{\phi}\|$) are:

$$
\operatorname{Exp}(\boldsymbol{\phi}) = \begin{bmatrix} \cos(a/2) \\ \dfrac{\boldsymbol{\phi}}{a}\sin(a/2) \end{bmatrix}, \qquad
J_r(\boldsymbol{\phi}) = \begin{cases}
I_3 - \dfrac{1}{2}K + \dfrac{1}{6}K^2, & a < 10^{-7}, \\[8pt]
I_3 - \dfrac{1 - \cos a}{a^2}K + \dfrac{a - \sin a}{a^3}K^2, & a \ge 10^{-7}.
\end{cases}
$$

---

## 2. Strapdown IMU Prediction & Exact Discrete Jacobian (`Core::predict`)

### 2.1 Axis Mapping, Lag Compensation & Calibration

1. **Board-to-FRD Mapping (`estimator.cpp:59-64`):** An orthogonal axis matrix $A \in SO(3)$ ($\det A = +1$, default `x,-y,-z` $\implies A = \operatorname{diag}(1, -1, -1)$) converts Betaflight raw MSP counts ($512\ \mathrm{counts}/g$, $16.4\ \mathrm{counts/(deg/s)}$) into FRD SI units $(\mathbf{a}_m, \mathbf{w}_m)$.
2. **Timestamp & Armed-Only Accelerometer Lead (`estimator.cpp:69-102`):** Sample time is $t = t_{\mathrm{reply}} - \tau_{\mathrm{imu}}$. When armed and $\tau_{\mathrm{acc}} > 0$ (used in Gazebo lockstep; `0.0 s` on real flights), a first-order differential lead $\mathbf{a}_{\mathrm{pred}} = \mathbf{a}_{\mathrm{raw}} + \frac{\tau_{\mathrm{acc}}}{\Delta t}(\mathbf{a}_{\mathrm{raw}} - \mathbf{a}_{\mathrm{last}})$ compensates low-pass filter phase lag without polluting pad ZUPT rest detection.
3. **Bias & Reciprocal Scale Correction (`eskf15_core.cpp:356-373`):** Using per-drone 6-side reciprocal gain $\mathbf{s}_A = \texttt{accel\_scale}$ and gyro scale $\mathbf{k}$ (default $\mathbf{1}_3$):

$$
\mathbf{a}_c = \mathbf{s}_A \odot (\mathbf{a}_m - \mathbf{a}_b), \qquad \mathbf{w}_c = \mathbf{k} \odot (\mathbf{w}_m - \mathbf{w}_b).
$$

### 2.2 Midpoint Strapdown Kinematics with Bortz Coning

By default (`euler_integration = false`, `eskf15_core.cpp:375-413`), each IMU interval $\Delta t$ integrates using a **midpoint scheme with the 2nd-order Bortz coning term**:

$$
\bar{\mathbf{w}} = \frac{1}{2}(\mathbf{w}_{c,\mathrm{prev}} + \mathbf{w}_c), \qquad \delta\boldsymbol{\theta}_{\mathrm{step}} = \bar{\mathbf{w}}\,\Delta t + \frac{\Delta t^2}{12}(\mathbf{w}_{c,\mathrm{prev}} \times \mathbf{w}_c),
$$

$$
\mathbf{q}_{1/2} = \operatorname{norm}\!\left(\mathbf{q}_k \otimes \operatorname{Exp}\!\left(\tfrac{1}{2}\delta\boldsymbol{\theta}_{\mathrm{step}}\right)\right), \qquad R_{\mathrm{eff}} = R(\mathbf{q}_{1/2}), \qquad \mathbf{a}_{\mathrm{eff}} = \frac{1}{2}(\mathbf{a}_{c,\mathrm{prev}} + \mathbf{a}_c),
$$

$$
\mathbf{a}_w = R_{\mathrm{eff}}\,\mathbf{a}_{\mathrm{eff}} + \mathbf{g}_{\mathrm{NED}},
$$

$$
\mathbf{p}_{k+1} = \mathbf{p}_k + \mathbf{v}_k \Delta t + \frac{1}{2}\mathbf{a}_w \Delta t^2, \qquad \mathbf{v}_{k+1} = \mathbf{v}_k + \mathbf{a}_w \Delta t, \qquad \mathbf{q}_{k+1} = \operatorname{norm}\!\left(\mathbf{q}_k \otimes \operatorname{Exp}(\delta\boldsymbol{\theta}_{\mathrm{step}})\right).
$$

If an IMU dropout exceeds $\Delta t > 0.10\ \mathrm{s}$, kinematics resets midpoint history and `inflate_for_gap(dt)` adds closed-form integrated random-walk variance to $P$ (`eskf15_core.cpp:588-623`).

### 2.3 Exact Discrete Error-State Transition Matrix $F_x$ & Process Noise

Rather than truncating $e^{F\Delta t} \approx I + F\Delta t$, `Core::transition_matrix` (`eskf15_core.cpp:449-504`) computes the **exact discrete Jacobian** of the midpoint propagator above. Letting $D_{s_a} = \operatorname{diag}(\mathbf{s}_A)$, $D_k = \operatorname{diag}(\mathbf{k})$, $S_a = [\mathbf{a}_{\mathrm{eff}}]_\times$, $J_r = J_r(\delta\boldsymbol{\theta}_{\mathrm{step}})$, $J_{r,h} = J_r(\frac{1}{2}\delta\boldsymbol{\theta}_{\mathrm{step}})$, $R_\Delta^T = R(\operatorname{Exp}(\delta\boldsymbol{\theta}_{\mathrm{step}}))^T$, and $M = R(\operatorname{Exp}(\frac{1}{2}\delta\boldsymbol{\theta}_{\mathrm{step}}))^T$:

$$
F_x = \begin{bmatrix}
I_3 & I_3 \Delta t & -\frac{1}{2} R_{\mathrm{eff}} S_a M\,\Delta t^2 & -\frac{1}{2} R_{\mathrm{eff}} D_{s_a}\,\Delta t^2 & \frac{1}{4}(R_{\mathrm{eff}} S_a J_{r,h} D_k)\,\Delta t^3 \\
0 & I_3 & -R_{\mathrm{eff}} S_a M\,\Delta t & -R_{\mathrm{eff}} D_{s_a}\,\Delta t & \frac{1}{2}(R_{\mathrm{eff}} S_a J_{r,h} D_k)\,\Delta t^2 \\
0 & 0 & R_\Delta^T & 0 & -J_r D_k\,\Delta t \\
0 & 0 & 0 & I_3 & 0 \\
0 & 0 & 0 & 0 & I_3
\end{bmatrix} \in \mathbb{R}^{15\times 15}.
$$

Compared to first-order Solà Eq. (270), $F_x$ retains five exact discrete terms: (1) $-J_r D_k \Delta t$ on gyro bias, (2) half-step rotation $M$ on attitude-to-velocity/position coupling, (3) gyro-bias-to-velocity/position coupling through $R_{\mathrm{eff}}$, (4) $\Delta t^2$ position sensitivity blocks, and (5) calibration diagonals $D_{s_a}, D_k$.

??? note "Full Derivation: Exact Discrete Error-State Transition Matrix $F_x$"
    Let true quantities satisfy $\mathbf{p}_t = \mathbf{p} + \delta\mathbf{p}$, $\mathbf{v}_t = \mathbf{v} + \delta\mathbf{v}$, $R_t = R\exp([\delta\boldsymbol{\theta}]_\times)$, $\mathbf{a}_{b,t} = \mathbf{a}_b + \delta\mathbf{a}_b$, $\mathbf{w}_{b,t} = \mathbf{w}_b + \delta\mathbf{w}_b$.

    1. **Attitude error block ($\delta\boldsymbol{\theta}_{k+1}$):** With true calibrated rate $\mathbf{w}_{c,t} = \mathbf{w}_c - D_k \delta\mathbf{w}_b$ and step increment $\delta\boldsymbol{\theta}_{\mathrm{step},t} = \delta\boldsymbol{\theta}_{\mathrm{step}} - D_k\delta\mathbf{w}_b \Delta t$:

        $$
        R_{k+1}\exp([\delta\boldsymbol{\theta}_{k+1}]_\times) = R_k \exp([\delta\boldsymbol{\theta}_k]_\times) \exp([\delta\boldsymbol{\theta}_{\mathrm{step}} - D_k\delta\mathbf{w}_b\Delta t]_\times).
        $$

        Left-multiplying by $R_{k+1}^T = R_\Delta^T R_k^T$ (where $R_\Delta = \exp([\delta\boldsymbol{\theta}_{\mathrm{step}}]_\times)$) and applying the adjoint identity $R_\Delta^T \exp([\delta\boldsymbol{\theta}_k]_\times) R_\Delta = \exp([R_\Delta^T \delta\boldsymbol{\theta}_k]_\times)$ plus the right-Jacobian linearization $\exp([\boldsymbol{\phi} + \delta\boldsymbol{\phi}]_\times) \approx \exp([\boldsymbol{\phi}]_\times)\exp([J_r(\boldsymbol{\phi})\delta\boldsymbol{\phi}]_\times)$ yields:

        $$
        \delta\boldsymbol{\theta}_{k+1} = R_\Delta^T \delta\boldsymbol{\theta}_k - J_r(\delta\boldsymbol{\theta}_{\mathrm{step}}) D_k \Delta t\,\delta\mathbf{w}_b.
        $$

    2. **Half-step attitude perturbation ($\delta\boldsymbol{\theta}_{1/2}$):** Applying the exact same identity over $\frac{1}{2}\delta\boldsymbol{\theta}_{\mathrm{step}}$ gives:

        $$
        \delta\boldsymbol{\theta}_{1/2} = M\,\delta\boldsymbol{\theta}_k - \frac{1}{2} J_{r,h} D_k \Delta t\,\delta\mathbf{w}_b, \qquad M = R\!\left(\operatorname{Exp}\!\left(\tfrac{1}{2}\delta\boldsymbol{\theta}_{\mathrm{step}}\right)\right)^T.
        $$

    3. **World acceleration perturbation ($\delta\mathbf{a}_w$):** Perturbing $\mathbf{a}_{w,t} = R_{\mathrm{eff}}(I_3 + [\delta\boldsymbol{\theta}_{1/2}]_\times)(\mathbf{a}_{\mathrm{eff}} - D_{s_a}\delta\mathbf{a}_b) + \mathbf{g}_{\mathrm{NED}}$ to first order and using $[\delta\boldsymbol{\theta}_{1/2}]_\times \mathbf{a}_{\mathrm{eff}} = -[\mathbf{a}_{\mathrm{eff}}]_\times \delta\boldsymbol{\theta}_{1/2} = -S_a \delta\boldsymbol{\theta}_{1/2}$:

        $$
        \delta\mathbf{a}_w = -R_{\mathrm{eff}} S_a M\,\delta\boldsymbol{\theta}_k - R_{\mathrm{eff}} D_{s_a}\,\delta\mathbf{a}_b + \frac{1}{2} R_{\mathrm{eff}} S_a J_{r,h} D_k \Delta t\,\delta\mathbf{w}_b.
        $$

    4. **Velocity & position blocks:** Substituting $\delta\mathbf{a}_w$ into $\delta\mathbf{v}_{k+1} = \delta\mathbf{v}_k + \delta\mathbf{a}_w \Delta t$ and $\delta\mathbf{p}_{k+1} = \delta\mathbf{p}_k + \delta\mathbf{v}_k \Delta t + \frac{1}{2}\delta\mathbf{a}_w \Delta t^2$ reproduces every block of $F_x$ in `eskf15_core.cpp:449-504` verbatim.

Covariance and optional `ColoredBias` states propagate via (`eskf15_core.cpp:507-580`):

$$
P_{k+1} = \operatorname{sym}\!\big(F_x P_k F_x^T + Q_d\big), \qquad Q_d = \operatorname{diag}(\mathbf{q}_p, \mathbf{q}_v, \mathbf{q}_\theta, \mathbf{q}_{a_b}, \mathbf{q}_{w_b}),
$$

with $\mathbf{q}_v = \sigma_a^2 \Delta t\,\mathbf{1}_3$, $\mathbf{q}_\theta = (\mathbf{k}\odot\mathbf{k})\sigma_w^2 \Delta t$, $\mathbf{q}_{a_b} = \sigma_{aw}^2 \Delta t\,\operatorname{diag}(1,1,s_{aw,z}^2)$, $\mathbf{q}_{w_b} = \sigma_{ww}^2 \Delta t\,\mathbf{1}_3$, and for each OU bias slot $s$ with decay $r_s = 1$ (constant map slot) or $r_s = e^{-\Delta t/\tau}$ ($\tau = 0.454\ \mathrm{s}$ for GSC tracks):

$$
X \leftarrow (F_x X)\operatorname{diag}(\mathbf{r}), \qquad B \leftarrow \operatorname{sym}\!\big(\operatorname{diag}(\mathbf{r}) B \operatorname{diag}(\mathbf{r}) + I_{3m} - \operatorname{diag}(\mathbf{r})^2\big), \qquad \mathbf{u} \leftarrow \operatorname{diag}(\mathbf{r})\,\mathbf{u}.
$$

---

## 3. Hierarchical Out-of-Sequence Measurement (OOSM) Rewind & Replay

Camera capture, lens distortion, TensorRT inference, and ROS transport introduce $25\text{--}50\ \mathrm{ms}$ of latency—during which a racing quadcopter flying at $15\ \mathrm{m/s}$ travels $0.4\text{--}0.75\ \mathrm{m}$. Fusing a sighting at *arrival* time biases both position and velocity. Both `gate_detector_node` and `gsc_node` therefore stamp every sighting at exact capture time:

$$
t_{\mathrm{cap}} = t_{\mathrm{img\_header}} + \texttt{cam\_dt\_s}, \qquad \texttt{cam\_dt\_ms} = -22.0\ \mathrm{ms}.
$$

Sulimo resolves delayed and asynchronous sightings with a **two-level OOSM architecture**:

```mermaid
sequenceDiagram
    participant IMU as Betaflight IMU (200 Hz)
    participant Core as eskf::Core (1.2 s Ring Buffer)
    participant MF as MapFusion (0.15 s OOSM Log)
    participant ML as Main Net (ml)
    participant GSC as GSC (partial)

    IMU->>Core: predict(t_1 .. t_N) -> push Snapshots
    ML->>MF: sighting(t_cap = t_k)
    MF->>Core: rewind_begin(t_k) -> restore Snapshot k
    MF->>Core: landmark update at t_k
    MF->>Core: rewind_end() -> replay IMU t_{k+1}..t_N
    GSC->>MF: delayed partial sighting(t_cap = t_j < t_k)
    Note over MF,Core: Level 2 OOSM (t_k - t_j <= 0.15 s)
    MF->>Core: rewind_begin(t_j), fuse GSC at t_j
    MF->>Core: re-offer ML group at t_k ("redo:*")
    MF->>Core: rewind_end() -> replay IMU to t_N
```

1. **Level 1 — ESKF Ring-Buffer Rewind (`eskf15_core.cpp:645-756`, `ESKF15_REWIND_S = 1.2 s`):** Every `predict()` appends a complete `Snap` (nominal state, $P$, `ColoredBias`, raw IMU sample, and any pad events) to `std::deque<Snap>`. When a sighting arrives for capture epoch $t_{\mathrm{cap}}$:
   - `rewind_begin` locates the nearest IMU snapshot $t_k$ to $t_{\mathrm{cap}}$, slices `buf[k+1..end]` into `tail`, and restores the filter state to epoch $t_k$.
   - All measurements sharing $t_{\mathrm{cap}}$ are batched inside a single `scope_begin`/`scope_end` rewind window (`VIS_CAP_BATCH = true`).
   - `rewind_end` writes the updated state back to snapshot $k$ and deterministically replays every IMU sample and recorded pad event (`apply_rest`, `apply_zupt`, `apply_level_fc`) in `tail` up to the present timestamp.
2. **Level 2 — Multi-Detector OOSM Replay (`MapFusion::oosm`, `map_fusion.cpp:550-630`, `oosm_s = 0.15 s`):** Because `ml` and `gsc` run concurrently on two CUDA streams, a GSC partial sighting from frame $t_j$ can arrive *after* a main-net sighting from a newer frame $t_k > t_j$ has already been fused. If $t_k - t_j \le 0.15\ \mathrm{s}$, `MapFusion` restores its internal association/view history to the state prior to $t_j$, rewinds `eskf::Core` past $t_k$ to $t_j$, fuses the delayed group, and deterministically re-offers every later group in chronological order.

---

## 4. Measurement Models, Jacobians & Covariance Modeling

### 4.1 Camera Extrinsics & Mid-Plane Shift

Sightings arrive from OpenCV camera coordinates $\mathbf{p}_{\mathrm{cv}}$ (`+x` right, `+y` down, `+z` forward) and transform to body FRD via the fixed axis permutation $P_{\mathrm{cv}\to\mathrm{mod}}$, up-positive camera mount pitch $\alpha_{\mathrm{tilt}}$, and lever arm $\mathbf{t}_{\mathrm{cam}}^b = \texttt{camera\_offset\_body\_m}$ (`gsc_chain.cpp:272-296`):

$$
B_{\mathrm{cv}\to b} = R_y(\alpha_{\mathrm{tilt}}) P_{\mathrm{cv}\to\mathrm{mod}}, \qquad
P_{\mathrm{cv}\to\mathrm{mod}} = \begin{bmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}, \qquad
\mathbf{p}_b = B_{\mathrm{cv}\to b}\,\mathbf{p}_{\mathrm{cv}} + \mathbf{t}_{\mathrm{cam}}^b.
$$

Front-face PnP sightings are shifted $0.05\ \mathrm{m}$ (`GATE_DEPTH_HALF_M`) away from the camera along the gate normal (or camera ray) onto the gate mid-plane so face-plane and amodal/GSC fixes share one consistent datum (`map_fusion.cpp:230-251`).

### 4.2 Full 3D Gate Landmark Model & Exact Jacobian

For a gate opening center $\mathbf{p}_L^w$ in world NED (`eskf15_core.cpp:1143-1156`), the predicted body-frame gate position is:

$$
\mathbf{h}_0(\mathbf{x}) = R^T (\mathbf{p}_L^w - \mathbf{p}^w), \qquad \mathbf{y}_{\mathrm{innov}} = \mathbf{p}_b - \mathbf{h}_0(\mathbf{x}).
$$

Perturbing $\mathbf{p}^w \leftarrow \mathbf{p}^w + \delta\mathbf{p}$ and $R \leftarrow R(I_3 + [\delta\boldsymbol{\theta}]_\times)$ gives:

$$
\mathbf{h}(\mathbf{x} \oplus \delta\mathbf{x}) = (I_3 - [\delta\boldsymbol{\theta}]_\times) R^T(\mathbf{p}_L^w - \mathbf{p}^w - \delta\mathbf{p}) \approx \mathbf{h}_0 - R^T\delta\mathbf{p} + [\mathbf{h}_0]_\times \delta\boldsymbol{\theta},
$$

yielding the exact $3 \times 15$ measurement Jacobian:

$$
H = \begin{bmatrix} -R^T & 0_{3\times 3} & [\mathbf{h}_0]_\times & 0_{3\times 3} & 0_{3\times 3} \end{bmatrix} \in \mathbb{R}^{3\times 15}.
$$

### 4.3 Range-vs-Transverse Noise, View-Correlated Deweighting & R5 Ray Inflation

![Anisotropic PnP Uncertainty, R5 Inflation, Bearing-Only and GSC Subspace](../assets/math_pnp_anisotropic_cov.svg)

Monocular PnP depth error scales quadratically/anisotropically along the viewing ray while lateral pixel error remains much tighter. With camera ray $\mathbf{p}_c = \mathbf{p}_b - \mathbf{t}_{\mathrm{cam}}^b$, range $r = \|\mathbf{p}_c\|$, and unit ray $\mathbf{u} = \mathbf{p}_c / r$ (`map_fusion.cpp:283-354`):

$$
V_0 = \sigma_t^2 I_3 + (\sigma_r^2 - \sigma_t^2)\,\mathbf{u}\mathbf{u}^T + M_{\mathrm{body}}, \qquad M_{\mathrm{body}} = R^T \operatorname{diag}(h^2, h^2, v^2)\,R,
$$

where measured survey map error is $(h, v) = (0.060, 0.027)\ \mathrm{m}$, transverse noise is $\sigma_t = \max(k_t r,\, t_f)$ ($k_t = 0.02$, $t_f = 0.011\ \mathrm{m}$ in `gpn`), and radial noise is $\sigma_r = \max\!\big(k_r r,\ \alpha_{\mathrm{px}} r \frac{\max(e_{\mathrm{reproj}}, 0.5)}{\sqrt{\max(A_{\mathrm{px}}, 1)}},\ r_f\big)$ ($k_r = 0.03$, $\alpha_{\mathrm{px}} = 3.5$, $r_f = 0.041\ \mathrm{m}$).

- **View-Correlated Temporal Deweighting (`map_fusion.cpp:842-874`):** Consecutive video frames from nearly the same viewpoint share correlated systematic PnP/reprojection errors; treating them as independent collapses filter covariance unrealistically. Over lookback $\tau_c = 1.0\ \mathrm{s}$ on the same gate with camera-to-gate view vector $\mathbf{v} = (\mathbf{p}^w + R\mathbf{t}_{\mathrm{cam}}^b) - \mathbf{p}_L^w$:

$$
\rho(\mathbf{v}_i, \mathbf{v}) = \rho_{\mathrm{floor}} + (\rho_{\mathrm{peak}} - \rho_{\mathrm{floor}})\exp\!\left(-\frac{1}{2}\left[\left(\frac{\Delta\theta(\mathbf{v}_i,\mathbf{v})}{\sigma_{\Delta\theta}}\right)^2 + \left(\frac{\ln(\|\mathbf{v}_i\|/\|\mathbf{v}\|)}{\sigma_{\ln r}}\right)^2\right]\right), \qquad f = 1 + \sum_{t_i \in [t_{\mathrm{cap}}-\tau_c,\, t_{\mathrm{cap}}]} w_i\,\rho_i,
$$

  with `runs/course.yaml` setting $(\rho_{\mathrm{peak}}, \sigma_{\Delta\theta}, \sigma_{\ln r}, \rho_{\mathrm{floor}}) = (0.9, 3.0^\circ, 1.0, 0.3)$ and scaling $V \leftarrow f\,V_0$.

- **R5 Honest Along-Ray Inflation (`eskf15_core.cpp:1159-1199`):** Planar IPPE range can occasionally suffer depth jumps while bearing remains accurate. Using unit ray $\hat{\mathbf{u}} = \mathbf{p}_b/\|\mathbf{p}_b\|$, along-ray residual $r_a = \hat{\mathbf{u}}^T \mathbf{y}_{\mathrm{innov}}$, and along-ray innovation variance $S_a = \hat{\mathbf{u}}^T S \hat{\mathbf{u}}$, if $r_a^2 / S_a > \chi^2_{\mathrm{ray}}$ (`3.841`), Sulimo inflates **only along the range ray** (Brink 2017):

$$
V_c = fV + \left(\frac{r_a^2}{\chi^2_{\mathrm{ray}}} - S_a\right)\hat{\mathbf{u}}\hat{\mathbf{u}}^T.
$$

### 4.4 Bearing-Only Gate Updates

When range is untrusted or exceeds `LOC_MAX_RANGE_M = 18.0 m` (`map_fusion.cpp:1154-1164, 1398-1425`), the sighting is projected onto the measured camera ray $\mathbf{u}$ at the filter's predicted depth $d_{\mathrm{along}} = \mathbf{u}^T(\mathbf{h}_0 - \mathbf{t}_{\mathrm{cam}}^b)$ (rejecting rays $\ge 60^\circ$ off-axis):

$$
\mathbf{p}_b^{\mathrm{proj}} = \mathbf{t}_{\mathrm{cam}}^b + d_{\mathrm{along}}\,\mathbf{u} \implies \mathbf{y}_{\mathrm{innov}} = -(I_3 - \mathbf{u}\mathbf{u}^T)(\mathbf{h}_0 - \mathbf{t}_{\mathrm{cam}}^b),
$$

paired with radial variance $\sigma_r = 50.0\ \mathrm{m}$ and transverse variance $\sigma_t = 3.0 \max(k_t d_{\mathrm{along}}, 0.20\ \mathrm{m})$, preserving the exact $3 \times 15$ $H$ matrix while zeroing depth influence.

### 4.5 Close-Range GSC Partial-Edge Subspace & Stacked-Gate Updates

Close to a gate, when the frame clips off the image edges, `gsc_node` extracts a rank-$k$ ($k \in \{1, 2, 3\}$) subspace sighting $(\mathbf{p}_b, U \in \mathbb{R}^{3\times k}, R_{\mathrm{sub}} \in \mathbb{R}^{k\times k})$ by projecting the Cauchy-IRLS Cramér–Rao pose covariance $S_6$ into camera gate-center coordinates $S_c = J_c S_6 J_c^T + \Sigma_{\mathrm{reg}}$, restricting to well-observed directions ($\sqrt{\lambda_q} \le 0.5\ \mathrm{m}$; e.g., orthogonal to a single visible bar), and rotating into body FRD (`gsc_solver.cpp`, `gsc_decide.cpp`).

- **Moment-Matched Stack Mixture (`9t`/`9b`, `eskf15_core.cpp:1239-1275`):** When a partial sighting cannot disambiguate stacked openings `9t` and `9b`, `landmark_partial` forms the moment-matched Gaussian over the candidate openings $A = [\mathbf{p}_{L,1}, \dots, \mathbf{p}_{L,n}]^T$:

$$
\bar{\mathbf{p}}_L = \frac{1}{n}\sum_{j=1}^n \mathbf{p}_{L,j}, \qquad D = U^T R^T (A - \bar{\mathbf{p}}_L)^T \in \mathbb{R}^{k\times n}, \qquad V_{\mathrm{alias}} = R_{\mathrm{sub}} + \frac{1}{n} D D^T.
$$

- **Subspace Measurement & OU Correlation (`eskf15_core.cpp:1248-1393`, `map_fusion.cpp:1545-1603`):**

$$
H_k = U^T H \in \mathbb{R}^{k\times 15}, \qquad \mathbf{r}_k = U^T(\mathbf{p}_b - \mathbf{h}_0(\bar{\mathbf{p}}_L)) - H_u \mathbf{u},
$$

  splitting $R_n = \operatorname{sym}(R_{\mathrm{sub}}) + \sigma_{\mathrm{floor}}^2 I_k$ ($\sigma_{\mathrm{floor}} = 0.05\ \mathrm{m}$) into white noise $\eta R_n$ ($\eta = 0.25$) plus an OU track-bias state ($\tau = 0.454\ \mathrm{s}$) with $H_b = \sqrt{(1-\eta)R_n}\,U^T$. Partial updates apply a strict hard $\chi^2_{0.99}(k)$ gate (`{6.635, 9.210, 11.345}`) with no soft inflation.

### 4.6 Gate Normal, Euler Yaw, Pad ZUPT & FC Level Updates

| Measurement | Residual $\mathbf{r}$ | Non-zero Jacobian Block | Noise $V$ & Notes |
|---|---|---|---|
| **Gate normal** ($r \le 6\ \mathrm{m}$) | $\operatorname{sign}(\hat{\mathbf{n}}_b\cdot\mathbf{h}_0)\hat{\mathbf{n}}_b - R^T\mathbf{n}_L$ | $H_\theta = [R^T\mathbf{n}_L]_\times$ | $(\sqrt{f}\sin 5^\circ)^2 I_3$ (`eskf15_core.cpp:1480`) |
| **Far gate yaw** ($r > 6\ \mathrm{m}$) | $\operatorname{wrap}(\psi_{\mathrm{meas}} - \psi)$ | $H_{\theta,\psi} = \big[0,\ \frac{\sin\phi}{\cos\theta},\ \frac{\cos\phi}{\cos\theta}\big]$ | $f\sigma_{\mathrm{ang}}^2$, `dof = 1` (`eskf15_orch.cpp:240`) |
| **Pad ZUPT** | $-\mathbf{v}$ | $H_v = I_3$ | $(0.01\ \mathrm{m/s})^2 I_3$ (ungated when props spin) |
| **Pad gravity level** | $\mathbf{a}_m - R^T(-\mathbf{g}_{\mathrm{NED}})$ | $H_\theta = [R^T(-\mathbf{g}_{\mathrm{NED}})]_\times$ | $(0.05\ \mathrm{m/s^2})^2 I_3$ (at rest only) |
| **Pad gyro bias** | $\mathbf{w}_m - \mathbf{w}_b$ | $H_{w_b} = I_3$ | $(0.002\ \mathrm{rad/s})^2 I_3$ (at rest only) |
| **FC level anchor** | $[-\sin\theta, \sin\phi\cos\theta, \cos\phi\cos\theta]^T - R^T\mathbf{e}_3$ | $H_\theta = [R^T\mathbf{e}_3]_\times$ | $\sin^2(10^\circ) I_3$, `dof = 2` (off in flight in `course.yaml`) |

On arming (`set_armed`), $P_{a_{b,z} a_{b,z}}$ is inflated to $(3.0 \times 0.10)^2 = 0.09\ \mathrm{(m/s^2)^2}$ (clearing cross-covariances) to absorb props-on vertical vibration rectification (`eskf15_core.cpp:759-777`).

??? note "Full Derivation: Landmark Jacobian $H$ and ZYX Euler Yaw Jacobian $H_{\theta,\psi}$"
    1. **Landmark body-frame Jacobian $H$:** For fixed world landmark $\mathbf{p}_L^w$, substitute $R_t^T = \exp(-[\delta\boldsymbol{\theta}]_\times) R^T \approx (I_3 - [\delta\boldsymbol{\theta}]_\times) R^T$ and $\mathbf{p}_t^w = \mathbf{p}^w + \delta\mathbf{p}$ into $\mathbf{h}(\mathbf{x}_t) = R_t^T(\mathbf{p}_L^w - \mathbf{p}_t^w)$:

        $$
        \mathbf{h}(\mathbf{x} \oplus \delta\mathbf{x}) \approx (I_3 - [\delta\boldsymbol{\theta}]_\times)\big(\mathbf{h}_0 - R^T\delta\mathbf{p}\big) \approx \mathbf{h}_0 - R^T\delta\mathbf{p} - [\delta\boldsymbol{\theta}]_\times \mathbf{h}_0 = \mathbf{h}_0 - R^T\delta\mathbf{p} + [\mathbf{h}_0]_\times \delta\boldsymbol{\theta},
        $$

        since $-[\mathbf{a}]_\times \mathbf{b} = +[\mathbf{b}]_\times \mathbf{a}$. The exact same perturbation applies to any world unit vector $\mathbf{n}_L$ observed in body frame ($\mathbf{h}_0 = R^T\mathbf{n}_L$), yielding $H_\theta = [\mathbf{h}_0]_\times$ for gate normals, pad gravity, and FC level updates.

    2. **ZYX Euler yaw Jacobian $H_{\theta,\psi}$:** For intrinsic ZYX Euler angles $R = R_z(\psi) R_y(\theta) R_x(\phi)$, the body-frame angular velocity relates to Euler rates via:

        $$
        \boldsymbol{\omega} = \begin{bmatrix} \dot{\phi} \\ 0 \\ 0 \end{bmatrix} + R_x(-\phi)\begin{bmatrix} 0 \\ \dot{\theta} \\ 0 \end{bmatrix} + R_x(-\phi)R_y(-\theta)\begin{bmatrix} 0 \\ 0 \\ \dot{\psi} \end{bmatrix}
        = \begin{bmatrix} 1 & 0 & -\sin\theta \\ 0 & \cos\phi & \sin\phi\cos\theta \\ 0 & -\sin\phi & \cos\phi\cos\theta \end{bmatrix}
        \begin{bmatrix} \dot{\phi} \\ \dot{\theta} \\ \dot{\psi} \end{bmatrix}.
        $$

        Inverting the lower-right $2\times 2$ block for $\delta\psi$ in terms of body-frame infinitesimal rotation $\delta\boldsymbol{\theta} = \boldsymbol{\omega}\,dt$ yields the third row directly:

        $$
        \delta\psi = \frac{\sin\phi}{\cos\theta}\,\delta\theta_y + \frac{\cos\phi}{\cos\theta}\,\delta\theta_z \implies H_{\theta,\psi} = \begin{bmatrix} 0 & \dfrac{\sin\phi}{\cos\theta} & \dfrac{\cos\phi}{\cos\theta} \end{bmatrix},
        $$

        matching `yaw_H` in `eskf15_orch.cpp:240` (with singularity guard $|\cos\theta| \ge 10^{-6}$).

---

## 5. Data Association & Multi-Gate Joint Compatibility (`MapFusion`)

1. **Per-Sighting Mahalanobis + Normal Score (`map_fusion.cpp:1130-1201`):** Each usable sighting is scored against all $N_g$ map openings:

$$
d_{i,g}^2 = \mathbf{r}_{i,g}^T (H_{i,g} P H_{i,g}^T + V_{i,g})^{-1} \mathbf{r}_{i,g} + \left(\frac{\arccos\!\big(\min(1,\, |(R\hat{\mathbf{n}}_b)\cdot \mathbf{a}_g|)\big)}{\sigma_{\mathrm{assoc},n}}\right)^2,
$$

   with $\sigma_{\mathrm{assoc},n} = 8^\circ$, admitting up to 3 candidate gates passing $\chi^2_{0.99}(\mathrm{dof})$ (`13.277` with normal, `11.345` without).
2. **Joint Compatibility (`joint_landmark_nis`, Neira & Tardós 2001; `eskf15_core.cpp:1498-1533`):** When multiple sightings appear in one frame (up to 4 largest by pixel area), `MapFusion` evaluates distinct-gate assignments jointly using the stacked innovation covariance:

$$
S_{\mathrm{joint}} = H_b P H_b^T + \operatorname{blkdiag}(V_1,\dots,V_m), \qquad \mathrm{NIS}_{\mathrm{joint}} = \mathbf{r}_b^T S_{\mathrm{joint}}^{-1} \mathbf{r}_b + \sum_{k=1}^m d_{\mathrm{normal},k}^2 \le \chi^2_{0.99}\!\left(\sum_{k=1}^m \mathrm{dof}_k\right).
$$

   Assignments are ranked by `(-cardinality, -n_ranged, nis_joint)`, and any sighting whose gate disagrees with a runner-up within `assoc_margin = 5.0` (`10.0` for bearing-only) is rejected as `"ambiguous"`.
3. **Lost Mode & Recovery (`Reloc` + `lost_exit`):** If horizontal uncertainty $\sigma_h = \sqrt{P_{00} + P_{11}}$ exceeds `lost_sigma_m` (`6.0 m`), normal updates halt while multi-frame odometry-tracked pose hypotheses (`Reloc`) and 3-frame joint compatibility (`lost_exit`, margin `13.8`) re-acquire the course safely.

---

## 6. Kalman Update, Joseph Form, ESKF Reset & Schmidt Consider

Every scalar, vector, or augmented measurement flows through one unified correction step (`Core::correct` / `Core::correct_aug`, `eskf15_core.cpp:865-1123`):

1. **Symmetrized Innovation & 2-Tier Adaptive Gate:**

$$
S = \operatorname{sym}(H P_0 H^T + V_0), \qquad \mathrm{NIS} = \mathbf{r}^T S^{-1} \mathbf{r}.
$$

   - **Hard reject:** $\mathrm{NIS} > \chi^2_{0.999}(\mathrm{dof})$ (`{1: 10.828, 2: 13.816, 3: 16.266}`).
   - **Soft adaptive inflation (Maybeck 1982):** If $\chi^2_{0.95}(\mathrm{dof}) < \mathrm{NIS} \le \chi^2_{0.999}(\mathrm{dof})$, scale $V \leftarrow (\mathrm{NIS}/\chi^2_{0.95}) V_0$ and recompute $S$.

2. **Kalman Gain & Schmidt Consider Projection:**

$$
K = P_0 H^T S^{-1}.
$$

   For aliased stacked-gate partial sightings (`alias_consider = true`), let $\hat{\mathbf{a}} = (\mathbf{p}_{9t} - \mathbf{p}_{9b})/\|\mathbf{p}_{9t} - \mathbf{p}_{9b}\|$ be the world stack axis and build the orthonormal consider basis $C \in \mathbb{R}^{15\times 3}$ covering position, velocity, and body-rotated accel bias along $\hat{\mathbf{a}}$ (`eskf15_core.cpp:1350-1363`):

$$
C = \begin{bmatrix} \hat{\mathbf{a}} & 0 & 0 \\ 0 & \hat{\mathbf{a}} & 0 \\ 0 & 0 & 0 \\ 0 & 0 & R^T\hat{\mathbf{a}} \\ 0 & 0 & 0 \end{bmatrix}, \qquad K \leftarrow K - C(C^T K).
$$

   Because $C^T K = 0$ and the covariance update uses the exact Joseph form below, the consider directions still contribute honestly to $S$ and $\chi^2$ gating while receiving **zero state correction and zero covariance reduction** ($C^T P_{\mathrm{post}} C = C^T P_0 C$).

3. **Guaranteed-PSD Joseph-Form Update:**

$$
\delta\mathbf{x} = K\mathbf{r}, \qquad P_1 = \operatorname{sym}\!\Big((I - K H) P_0 (I - K H)^T + K V K^T\Big).
$$

4. **Nominal Injection & ESKF Manifold Reset (Solà 2017, §6.3):**

$$
\mathbf{p} \leftarrow \mathbf{p} + \delta\mathbf{p}, \quad \mathbf{v} \leftarrow \mathbf{v} + \delta\mathbf{v}, \quad \mathbf{q} \leftarrow \operatorname{norm}\!\big(\mathbf{q} \otimes \operatorname{Exp}(\delta\boldsymbol{\theta})\big), \quad \mathbf{a}_b \leftarrow \mathbf{a}_b + \delta\mathbf{a}_b, \quad \mathbf{w}_b \leftarrow \mathbf{w}_b + \delta\mathbf{w}_b,
$$

$$
G = \operatorname{blkdiag}\!\left(I_6,\ I_3 - \left[\tfrac{1}{2}\delta\boldsymbol{\theta}\right]_\times,\ I_6\right), \qquad P \leftarrow \operatorname{sym}(G P_1 G^T).
$$

??? note "Full Derivation: Schmidt Consider Projection & Covariance Invariance"
    Suppose $C \in \mathbb{R}^{15\times c}$ has orthonormal columns ($C^T C = I_c$) spanning unobservable or consider directions (e.g., the vertical stack axis $\hat{\mathbf{a}}$ between `9t` and `9b`).

    1. **Zero state update along $C$:** Setting $K_s = (I - C C^T) K$ gives:

        $$
        C^T K_s = C^T(I - C C^T)K = (C^T - C^T)K = 0 \implies C^T \delta\mathbf{x} = C^T K_s \mathbf{r} = \mathbf{0}.
        $$

    2. **Exact covariance invariance along $C$:** Substituting $K_s$ into the Joseph-form update $P_1 = (I - K_s H) P_0 (I - K_s H)^T + K_s V K_s^T$ and projecting left and right by $C^T$ and $C$:

        $$
        C^T (I - K_s H) = C^T - (C^T K_s) H = C^T,
        $$

        $$
        C^T P_1 C = C^T P_0 C + (C^T K_s) V (K_s^T C) = C^T P_0 C.
        $$

        Meanwhile, cross-covariances $C^T P_1 (I - C C^T) = C^T P_0 (I - K_s H)^T (I - C C^T)$ remain consistent, $P_1$ remains strictly positive semi-definite (unlike the standard $(I - K H)P_0$ shortcut, which can lose symmetry/PSD when $K$ is modified!), and the innovation covariance $S = H P_0 H^T + V$ still reflects the full prior uncertainty along $C$.

---

## 7. Pad Initialization (`seed_from_rest`, `pad_pitch`, `init_from_gate`)

1. **Static IMU Seeding (`estimator.cpp:165-199`, `eskf15_orch.cpp:340-370`):** From stationary pad samples $(\bar{\mathbf{a}}, \bar{\mathbf{w}})$ with $\mathbf{a}_m = \mathbf{s}_A \odot \bar{\mathbf{a}}$:
   - Sets gravity magnitude $\|\mathbf{g}_{\mathrm{NED}}\| = \|\mathbf{a}_m\|$ (if within $\pm 0.30\ \mathrm{m/s^2}$ of $9.81$), removing residual scale error.
   - Extracts level attitude $\phi_0 = \operatorname{atan2}(-u_y, -u_z)$, $\theta_0 = \operatorname{atan2}(u_x, \sqrt{u_y^2 + u_z^2})$ from $\hat{\mathbf{u}} = \mathbf{a}_m/\|\mathbf{a}_m\|$.
   - Seeds $\mathbf{w}_{b,0} = \bar{\mathbf{w}}$ with per-drone Allan-variance prior `sigma_wb0` (`0.0005`–`0.001 rad/s`), $\mathbf{a}_{b,0} = \mathbf{0}$, and clears the rewind buffer (`mark_reset()`).
2. **Pad Camera-Pitch Calibration (`fusion_host.cpp:64-109, 171-246`):** On clean pre-arm sightings of Gate 1 (`init_gate`), solves by 50-step bisection over $\delta \in [-15^\circ, +15^\circ]$ for the pitch correction aligning measured gate elevation with known taped height $h_{\mathrm{gate}} - h_{\mathrm{cam}}$:

$$
\mathbf{w}(\delta) = R_{\mathrm{level}}(\phi, \theta)\,R_y(\delta)\,(\mathbf{p}_b - \mathbf{t}_{\mathrm{cam}}^b), \qquad \operatorname{atan2}\!\left(-w_z,\ \sqrt{w_x^2 + w_y^2}\right) = \operatorname{atan2}\!\left(h_{\mathrm{gate}} - h_{\mathrm{cam}},\ \sqrt{w_x^2 + w_y^2}\right).
$$

   Checks median pitch against `camera_tilt_planned_deg` ($\pm 4^\circ$) and applies `retilt_sighting` to every subsequent detection.
3. **Gate-1 Start Pose Reanchoring (`map_fusion.cpp:135-145, 639-665`):** From Gate 1's camera-facing normal $\hat{\mathbf{n}}_b$ and known gate axis $\mathbf{a}_g$:

$$
\mathbf{n}_{\mathrm{lvl}} = R_{\mathrm{level}}(\phi,\theta)\hat{\mathbf{n}}_b, \qquad \psi_0 = \operatorname{wrap}\!\big(\operatorname{atan2}(-a_{g,y}, -a_{g,x}) - \operatorname{atan2}(n_{\mathrm{lvl},y}, n_{\mathrm{lvl},x})\big),
$$

$$
R_0 = R_z(\psi_0) R_{\mathrm{level}}(\phi,\theta), \qquad \mathbf{p}_0 = \mathbf{p}_g^w - R_0 \mathbf{p}_b, \qquad \mathbf{v}_0 = \mathbf{0}.
$$

---

## 8. Key Default Parameters

| Mathematical Symbol | Parameter Key | Default Value | Source |
|---|---|---|---|
| $\sigma_a$, $\sigma_w$ | `ESKF15_SIGMA_A`, `ESKF15_SIGMA_W` | $0.0624\ \mathrm{m/s^2/\sqrt{Hz}}$, $0.00624\ \mathrm{rad/s/\sqrt{Hz}}$ | `params.yaml:34-35` |
| $\sigma_{aw}$, $\sigma_{ww}$ | `ESKF15_SIGMA_AW`, `ESKF15_SIGMA_WW` | $0.002\ \mathrm{m/s^2\sqrt{s}}$, $10^{-4}\ \mathrm{rad/s\sqrt{s}}$ | `params.yaml:36-37` |
| Rewind horizon / OOSM window | `ESKF15_REWIND_S`, `Settings::oosm_s` | $1.2\ \mathrm{s}$, $0.15\ \mathrm{s}$ (`gpn`) | `params.yaml:80`, `args.py:1786` |
| Camera latency offset | `cam_dt_ms` | $-22.0\ \mathrm{ms}$ | `autonomy.yaml:34` |
| View-correlation $(\rho_{\mathrm{peak}}, \sigma_{\Delta\theta}, \sigma_{\ln r}, \rho_{\mathrm{floor}})$ | `gate_map_view_corr` | $(0.9,\ 3.0^\circ,\ 1.0,\ 0.3)$, $\tau_c = 1.0\ \mathrm{s}$ | `runs/course.yaml:70-78` |
| Survey map error $(h, v)$ | `MAP_SIGMA_HV_MEASURED` | $(0.060,\ 0.027)\ \mathrm{m}$ | `map_fusion.py` |
| R5 ray gate $\chi^2_{\mathrm{ray}}$ | `R5_ALONG_GATE_CHI2` | $3.841$ | `eskf15_core.cpp:1159` |
| Partial OU $(\tau, \eta, \sigma_{\mathrm{floor}})$ | `partial_corr` | $0.454\ \mathrm{s}$, $0.25$, $0.05\ \mathrm{m}$ | `args.py:1928` |
| Max trusted range | `LOC_MAX_RANGE_M` | $18.0\ \mathrm{m}$ | `params.yaml` |
| Association margins | `assoc_margin`, `bearing_margin`, `stack_margin` | $5.0$, $10.0$, $13.8$ | `map_fusion.hpp` |

---

## 9. References

1. **Solà, J. (2017).** *Quaternion Kinematics for the Error-State Kalman Filter.* arXiv:1711.02508. *(15-state ESKF manifold, local right perturbation, Jacobian & reset §§5–6, App. C/E.)*
2. **Trawny, N., & Roumeliotis, S. I. (2005).** *Indirect Kalman Filter for 3D Attitude Estimation.* Univ. of Minnesota MARS Lab TR-2005-002. *(Indirect quaternion filter formulation & Hamilton vs. JPL conventions.)*
3. **Foehn, P., Brescianini, D., Kaufmann, E., Cieslewski, T., Gehrig, M., Muglikar, M., & Scaramuzza, D. (2022).** *AlphaPilot: Autonomous Drone Racing.* Autonomous Robots, 46, 307–320. *(Known-gate-map racing ESKF architecture.)*
4. **Lynen, S., Achtelik, M. W., Weiss, S., Chli, M., & Siegwart, R. (2013).** *A Robust and Modular Multi-Sensor Fusion Approach Applied to MAV Navigation.* IEEE/RSJ IROS, 3923–3929. *(Delayed-measurement snapshot ring buffer & OOSM rewind-replay.)*
5. **Neira, J., & Tardós, J. D. (2001).** *Data Association in Stochastic Mapping Using the Joint Compatibility Test.* IEEE Transactions on Robotics and Automation, 17(6), 890–897. *(Multi-gate joint compatibility NIS gating.)*
6. **Schmidt, S. F. (1966).** *Application of State-Space Methods to Navigation Problems.* Advances in Control Systems, vol. 3, 293–340. *(Schmidt consider-covariance Kalman gain projection.)*
7. **Bucy, R. S., & Joseph, P. D. (1968).** *Filtering for Stochastic Processes with Applications to Guidance.* Interscience Publishers. *(Guaranteed-PSD Joseph-form covariance update.)*
8. **Bar-Shalom, Y., & Fortmann, T. E. (1988).** *Tracking and Data Association*; **Bar-Shalom, Y., Li, X. R., & Kirubarajan, T. (2001).** *Estimation with Applications to Tracking and Navigation* (§8.2). *($\chi^2$ validation gating and colored measurement noise.)*
9. **Bryson, A. E., & Henrikson, L. J. (1968).** *Estimation Using Sampled Data Containing Sequentially Correlated Noise.* Journal of Spacecraft and Rockets, 5(6), 662–665; **Gelb, A. (1974).** *Applied Optimal Estimation* (§4.6). *(Ornstein–Uhlenbeck colored-bias state augmentation.)*
10. **Maybeck, P. S. (1982).** *Stochastic Models, Estimation, and Control*, Vol. 2, Ch. 10. *(Adaptive measurement covariance inflation.)*
11. **Brink, K. M. (2017).** *Partial-Update Schmidt-Kalman Filter.* Journal of Guidance, Control, and Dynamics, 40(9), 2214–2228. *(Directional/partial covariance deweighting along degenerate axes.)*
12. **Collins, T., & Bartoli, A. (2014).** *Infinitesimal Plane-Based Pose Estimation.* International Journal of Computer Vision (IJCV), 109(3), 252–286. *(Planar IPPE PnP & two-fold ambiguity handling.)*
13. **Hartley, R., & Zisserman, A. (2004).** *Multiple View Geometry in Computer Vision* (Ch. 5 & A5); **Vakhitov, A., et al. (2021).** *Uncertainty-Aware Camera Pose Estimation from Points and Lines* (CVPR 2021). *(Gauss–Newton Cramér–Rao pose covariance propagation.)*
14. **Bortz, J. E. (1971).** *A New Mathematical Formulation for Strapdown Inertial Navigation.* IEEE Transactions on Aerospace and Electronic Systems, AES-7(1), 61–66. *(2nd-order coning vector correction $\frac{\Delta t^2}{12}(\boldsymbol{\omega}_{\mathrm{prev}} \times \boldsymbol{\omega})$.)*
15. **MonoRace (2025/2026).** arXiv:2601.15222. *(Far-gate yaw/normal de-rotation cutoff and pre-flight gate initialization.)*
