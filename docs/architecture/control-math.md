---
description: Mathematical formulation and derivations for Sulimo's quadcopter trajectory planning and control stack: minimum-snap QP, differential flatness with rotor drag, SE(3) tracking, tilt-prioritized SO(3) attitude control, and Betaflight RATE/throttle inversion.
---

# Control & Trajectory Mathematics

!!! abstract "At a Glance"
    - **Scope:** Complete mathematical formulation and derivations of Sulimo's offline trajectory planner and online geometric flight controller, verified line-by-line against `native/control/`.
    - **C++ implementation:** `native/control/traj/{minsnap,flatness,course_traj,se3_tracker}.{hpp,cpp}`, `native/control/{guidance,control_core}.{hpp,cpp}`, `ros2_ws/src/aigp_nodes/include/aigp_nodes/rate_level.hpp`, and `tools/traj/{keyframes,yaw_se3}.py`.
    - **Companion pages:** [Control Overview](control.md) · [State Estimation Mathematics](estimation-math.md) · [SE(3) Limits](../configuration/se3-limits.md) · [Glossary & Notation](../glossary.md).

```mermaid
flowchart LR
    subgraph Offline["Offline Planning (courses/&lt;name&gt;/)"]
        KF["keyframes.py<br/>Gate &amp; via knots"] --> QP["minsnap + course_traj<br/>7th-order min-snap QP &amp; scaling"]
        QP --> YAW["yaw_se3.py<br/>FOV DP + Whittaker smoother"]
        YAW --> CSV["SHA-256 Trajectory CSV<br/>(20-col or 28-col full-att)"]
    end

    subgraph Online["Online 100 Hz Control Loop (guidance_node)"]
        EST["ESKF State<br/>(p, v, q)"] --> PRED["Latency Prediction<br/>(predict_s = 0.03 s)"]
        CSV --> MR["Maneuver Regulation<br/>&amp; Flatness Reference"]
        PRED --> SE3["SE(3) Position Law<br/>+ Goodarzi Integral + Drag FF"]
        MR --> SE3
        SE3 --> THR["FcThrottlePath Inversion<br/>+ Voltage Scaling + Slew"]
        SE3 --> SO3["Tilt-Prioritized SO(3)<br/>Attitude &amp; Rate Law"]
        SO3 --> RATE["Betaflight RATE<br/>Stick Inversion"]
    end

    THR --> FC["Betaflight 4.4.3 FC<br/>(200 Hz MSP_SET_RAW_RC)"]
    RATE --> FC
```

---

## 1. Coordinate Frames, Rigid-Body Dynamics & Conventions

![World NED vs Body FRD and Camera Mount Extrinsics](../assets/math_frames_camera_tilt.svg)

| Symbol | Definition | Frame / Convention | Source |
|---|---|---|---|
| $\mathcal{W}$ | World frame (NED) | $+x$ North ($\mathbf{e}_1$), $+y$ East ($\mathbf{e}_2$), $+z$ Down ($\mathbf{e}_3 = [0,0,1]^T$). Altitude up is $-p_z$. | `flatness.hpp:6-16` |
| $\mathcal{B}$ | Body frame (FRD) | $+x_b$ Forward, $+y_b$ Right, $+z_b$ Down. | `flatness.hpp:6-9` |
| $R \in SO(3)$ | Rotation matrix $\mathcal{B} \to \mathcal{W}$ | Columns $R = [\mathbf{b}_1,\ \mathbf{b}_2,\ \mathbf{b}_3]$; $\mathbf{b}_3 = R\mathbf{e}_3$ points **body down**. | `flatness.hpp:28` |
| $\mathbf{q} \in S^3$ | Unit Hamilton quaternion $\mathcal{B} \to \mathcal{W}$ | Scalar-first $\mathbf{q} = [q_w, q_x, q_y, q_z]^T$. | `guidance.hpp:75` |
| $\boldsymbol{\omega} \in \mathbb{R}^3$ | Body angular velocity | $[\omega_x, \omega_y, \omega_z]^T$ in FRD ($\mathrm{rad/s}$); $\dot{R} = R[\boldsymbol{\omega}]_\times$. | `flatness.cpp:13-17` |
| $\psi, \theta, \phi$ | Intrinsic ZYX Euler angles | $R = R_z(\psi) R_y(\theta) R_x(\phi)$; yaw $\psi$ positive clockwise North $\to$ East. | `guidance.cpp:149-151` |
| $g$ | Gravitational acceleration | $g = 9.80665\ \mathrm{m/s^2}$, gravity vector $g\mathbf{e}_3 = [0, 0, +g]^T$. | `control_core.hpp:35` |

The skew-symmetric hat map $[\cdot]_\times : \mathbb{R}^3 \to \mathfrak{so}(3)$ and its inverse vee map $(\cdot)^\vee : \mathfrak{so}(3) \to \mathbb{R}^3$ are:

$$
[\boldsymbol{\omega}]_\times = \begin{bmatrix} 0 & -\omega_z & \omega_y \\ \omega_z & 0 & -\omega_x \\ -\omega_y & \omega_x & 0 \end{bmatrix}, \qquad \dot{R} = R[\boldsymbol{\omega}]_\times.
$$

### Translational Dynamics with Rotor & Fuselage Drag

Because $\mathbf{b}_3 = R\mathbf{e}_3$ points **body down**, collective rotor thrust accelerates the quadcopter along **$-\mathbf{b}_3$** (body up when upright). Letting $c = T / m \ge 0$ denote mass-normalized collective thrust ($\mathrm{m/s^2}$), $D = \operatorname{diag}(d_x, d_y, d_z)$ ($\mathrm{s^{-1}}$) linear rotor drag in body axes, and $k_q \ge 0$ ($\mathrm{m^{-1}}$) optional isotropic quadratic fuselage drag (`flatness.hpp:9`, `se3_tracker.cpp:201`):

$$
\dot{\mathbf{p}} = \mathbf{v}, \qquad \dot{\mathbf{v}} = g\mathbf{e}_3 - c\mathbf{b}_3 - R D R^T \mathbf{v} - k_q \|\mathbf{v}\|\,\mathbf{v}.
$$

### Cross-Frame Map ($z$-Down NED/FRD $\leftrightarrow$ $z$-Up ENU/FLU)

The differential-flatness equations in Faessler et al. (2018) are written in a $z$-up world/body frame. Sulimo converts seamlessly between NED/FRD and $z$-up via the orthogonal involution $C \in SO(3)$ (`flatness.hpp:7-8`, `flatness.cpp:19-26,80-86`):

$$
C = \operatorname{diag}(1, -1, -1), \qquad C^T = C, \qquad C^2 = I_3, \qquad C D C = D.
$$

Vectors transform as $\mathbf{v}_{\mathrm{up}} = C\mathbf{v}$, yaw flips sign ($\psi_{\mathrm{up}} = -\psi$), rotations conjugate as $R_{\mathrm{NED}} = C R_{\mathrm{up}} C$, and body rates/accelerations map as $\boldsymbol{\omega}_{\mathrm{FRD}} = C\boldsymbol{\omega}_{\mathrm{up}}$.

!!! note "Betaflight Attitude Sign Convention"
    Betaflight reports `roll_deg` right-wing-down positive (matching FRD), but reports `pitch_deg` **nose-down positive** (opposite FRD $+y$ pitch-up). Both `Guidance::attitude` and `control_core` negate Betaflight pitch ($\theta = -\operatorname{rad}(\text{pitch}_{\mathrm{BF}})$) before entering any control law (`guidance.cpp:51-52`, `control_core.cpp:127`).

---

## 2. Minimum-Snap Trajectory Generation (`minsnap`, `course_traj`, `keyframes`)

### 2.1 Piecewise-Polynomial Representation & Continuity

A course trajectory consists of $M$ segments with durations $T_0, \dots, T_{M-1}$ (`minsnap.hpp:7-9`, `course_traj.cpp:34`):

- **Position $(p_N, p_E, p_D)$:** Derivative order $r = 4$ (minimum snap) $\implies$ degree $2r - 1 = 7$ polynomials per segment in local time $t \in [0, T_i]$, providing $C^{2r-2} = C^6$ continuity across interior knots.
- **Heading $\psi$:** Derivative order $r = 2$ (minimum angular acceleration) $\implies$ degree $2r - 1 = 3$ cubic polynomials, providing $C^2$ continuity.

On segment $i$, the $k$-th derivative is evaluated directly from polynomial coefficients $\mathbf{c}_i = [c_{i,0}, \dots, c_{i,2r-1}]^T$:

$$
p_i^{(k)}(t) = \sum_{j=k}^{2r-1} c_{i,j}\,\frac{j!}{(j-k)!}\,t^{j-k}.
$$

### 2.2 Closed-Form Unconstrained Minimum-Snap QP

Following Richter, Bry & Roy (2016) (Eqs. 5, 7, 10–13; `minsnap.cpp:19-114`), we minimize integrated squared $r$-th derivative over the full course:

$$
J = \int_0^{T_{\mathrm{tot}}} \left(p^{(r)}(t)\right)^2 dt = \sum_{i=0}^{M-1} \mathbf{c}_i^T Q_i \mathbf{c}_i, \qquad J_{\mathrm{snap}} = J_N + J_E + J_D.
$$

Each segment Hessian $Q_i \in \mathbb{R}^{2r \times 2r}$ has exact closed-form entries:

$$
(Q_i)_{a,b} = \begin{cases}
\dfrac{a!}{(a-r)!}\dfrac{b!}{(b-r)!}\dfrac{T_i^{a+b-2r+1}}{a+b-2r+1}, & a \ge r \text{ and } b \ge r, \\[8pt]
0, & \text{otherwise.}
\end{cases}
$$

Rather than solving in raw polynomial coefficients (which suffers severe ill-conditioning at high order), `minsnap.cpp` maps coefficients to segment endpoint derivatives $\mathbf{d}_{\mathrm{seg},i} = [p_i^{(0)}(0),\dots,p_i^{(r-1)}(0),\ p_i^{(0)}(T_i),\dots,p_i^{(r-1)}(T_i)]^T$ through the invertible block matrix $A_i \in \mathbb{R}^{2r \times 2r}$:

$$
A_i \mathbf{c}_i = \begin{bmatrix} \mathbf{d}_i \\ \mathbf{d}_{i+1} \end{bmatrix}, \qquad (A_i)_{k,k} = k!, \qquad (A_i)_{r+k,j} = \frac{j!}{(j-k)!}\,T_i^{j-k} \quad (0 \le k < r,\ j \ge k).
$$

Accumulating overlapping $2r \times 2r$ blocks $A_i^{-T} Q_i A_i^{-1}$ into the global Hessian $R \in \mathbb{R}^{(M+1)r \times (M+1)r}$ yields $J = \mathbf{D}^T R \mathbf{D}$ over knot-major derivatives $\mathbf{D}$. Partitioning $\mathbf{D}$ into **fixed** indices $F$ (all waypoint positions, start/end rest derivatives $1\dots r-1$, and gate-center yaw knots) and **free** indices $P$ (interior velocity/accel/jerk derivatives and free via-knot headings) gives a strictly convex unconstrained QP solved in one Cholesky LDLT factorization (`minsnap.cpp:99-106`):

$$
\mathbf{d}_P^* = -R_{PP}^{-1} R_{PF}\,\mathbf{d}_F, \qquad \mathbf{c}_i = A_i^{-1} \begin{bmatrix} \mathbf{d}_i \\ \mathbf{d}_{i+1} \end{bmatrix}.
$$

??? note "Full Derivation: Endpoint-Derivative QP Reduction (Richter et al. 2016)"
    1. **Cost in segment coefficients:** On segment $i$ with $p_i(t) = \sum_{j=0}^{2r-1} c_{i,j} t^j$, the $r$-th derivative is $p_i^{(r)}(t) = \sum_{j=r}^{2r-1} \frac{j!}{(j-r)!} c_{i,j} t^{j-r}$. Squaring and integrating over $[0, T_i]$ yields:

        $$
        \int_0^{T_i} \big(p_i^{(r)}(t)\big)^2 dt = \sum_{a=r}^{2r-1}\sum_{b=r}^{2r-1} c_{i,a} c_{i,b} \frac{a!}{(a-r)!}\frac{b!}{(b-r)!} \int_0^{T_i} t^{a+b-2r}\,dt = \mathbf{c}_i^T Q_i \mathbf{c}_i.
        $$

    2. **Change of variables to knot derivatives:** Evaluating derivatives $0\dots r-1$ at $t=0$ and $t=T_i$ gives the linear bijection $A_i \mathbf{c}_i = [\mathbf{d}_i;\,\mathbf{d}_{i+1}]$. Substituting $\mathbf{c}_i = A_i^{-1}[\mathbf{d}_i;\,\mathbf{d}_{i+1}]$ transforms the segment cost into $[\mathbf{d}_i^T,\ \mathbf{d}_{i+1}^T]\,(A_i^{-T} Q_i A_i^{-1})\,[\mathbf{d}_i;\,\mathbf{d}_{i+1}]$. Because adjacent segments share the exact same knot vector $\mathbf{d}_i$, $C^{r-1}$ continuity is satisfied *automatically* by construction without Lagrange multipliers.
    3. **Unconstrained optimality:** Permuting the assembled global vector $\mathbf{D}$ into fixed values $\mathbf{d}_F$ and free interior derivatives $\mathbf{d}_P$ gives:

        $$
        J(\mathbf{d}_P) = \begin{bmatrix} \mathbf{d}_F^T & \mathbf{d}_P^T \end{bmatrix} \begin{bmatrix} R_{FF} & R_{FP} \\ R_{PF} & R_{PP} \end{bmatrix} \begin{bmatrix} \mathbf{d}_F \\ \mathbf{d}_P \end{bmatrix} = \mathbf{d}_F^T R_{FF}\mathbf{d}_F + 2\mathbf{d}_P^T R_{PF}\mathbf{d}_F + \mathbf{d}_P^T R_{PP}\mathbf{d}_P.
        $$

        Since $R_{PP} \succ 0$ is symmetric positive definite for all $T_i > 0$, setting $\nabla_{\mathbf{d}_P} J = 2(R_{PF}\mathbf{d}_F + R_{PP}\mathbf{d}_P) = \mathbf{0}$ yields the unique global minimizer $\mathbf{d}_P^* = -R_{PP}^{-1} R_{PF}\mathbf{d}_F$.

### 2.3 Gate Keyframes, Time Allocation & Collision Repair

- **Gate Bracketing (`tools/traj/keyframes.py`):** To pass square through each gate opening (Mellinger & Kumar 2011), each gate generates three collinear keyframes along its unit through-axis $\hat{\mathbf{a}}$: $\mathbf{c}_g - d_{\mathrm{pass}}\hat{\mathbf{a}}$ (free heading), $\mathbf{c}_g$ (fixed heading $\psi = \operatorname{atan2}(a_E, a_N)$), and $\mathbf{c}_g + d_{\mathrm{pass}}\hat{\mathbf{a}}$ (free heading), with default $d_{\mathrm{pass}} = 1.0\ \mathrm{m}$ (`0` for diagonal apex-cut lines).
- **Feasibility Set (`course_traj.cpp:215-220`):** With safety margin $m = 0.15$ and $k = 1 - m$, every sampled point must satisfy:

$$
\big(\text{allow\_inverted} \lor \theta \le k\theta_{\max}\big), \quad c_{\max} \le k c_{\lim,\max}, \quad c_{\min} \ge (1+m)c_{\lim,\min}, \quad \max_j |\omega_j| \le k\omega_{\max}, \quad \|\mathbf{v}\| \le k v_{\max}.
$$

- **Time Allocation Pipelines (`course_traj.cpp:39-82, 222-374`):**
  1. **Uniform Ratio Optimization (standard upright courses):** Minimizes $\log J_{\mathrm{snap}}$ at fixed total duration $T_{\mathrm{tot}}$ via gradient descent in log-times $u_i = \log T_i$ with $T_i(\mathbf{u}) = T_{\mathrm{tot}} e^{u_i} / \sum_j e^{u_j}$, followed by bisection (`scale_to_limits`) on a global scalar $\alpha$ scaling all $T_i \leftarrow \alpha T_i$ until exact peak feasibility.
  2. **Per-Segment Allocation (`--per-seg`, aggressive racing & Split-S):** Seeds from `optimise_ratios` + `scale_to_limits`, enforces $T_i \ge \max_j T_j / 12$ (keeping the $\mathcal{O}((T_{\max}/T_{\min})^7)$ Hessian well-conditioned in FP64), and iterates 60 outer passes computing per-segment physics-scaled utilization:

$$
u_i = \max_{t \in [t_i, t_{i+1}]} \max\!\left(\frac{\|\mathbf{v}\|}{k v_{\max}},\ \sqrt{\frac{\tan(\min(\theta,1.5))}{\tan(\min(k\theta_{\max},1.5))}},\ \left(\frac{c^2 - g^2}{(k c_{\max})^2 - g^2}\right)^{1/4},\ \sqrt{\frac{g - c}{\max(0.5, g - (1+m)c_{\min})}},\ \sqrt[3]{\frac{\max_j|\omega_j|}{k\omega_{\max}}}\right),
$$

  updating segment durations smoothly across neighbors and retaining the shortest globally feasible trajectory.

- **Exact Clearance & Midpoint Repair (`course_traj.cpp:376-407`, `gen_traj.cpp:146-160`):** Each gate is modeled as four AABB bars (`inner = 1.4986 m`, `outer = 2.69875 m`, `depth = 0.05 m`). Transforming $\mathbf{p}(t) - \mathbf{c}_g$ into the gate frame, exact sphere-vs-AABB clearance against propeller radius $r_{\mathrm{prop}} = 0.27\ \mathrm{m}$ is:

$$
d_{\mathrm{clear}} = \left\|\max\!\big(|\mathbf{p}_{\mathrm{loc}} - \mathbf{c}_{\mathrm{bar}}| - \mathbf{h}_{\mathrm{bar}},\ \mathbf{0}\big)\right\|_2 - r_{\mathrm{prop}}.
$$

  If $d_{\mathrm{clear}} < 0$ (or altitude $-p_z < 0.4\ \mathrm{m}$), `gen_traj` inserts a midpoint keyframe on the offending segment, halves its duration, and refits (Richter Sec. 3.5; up to 10 repairs).

### 2.4 Tilt-Aware Yaw Optimization (`tools/traj/yaw_se3.py`)

With positions and timing frozen, `yaw_se3.py` optimizes heading $\psi(t)$ for a specific camera mount pitch $\theta_{\mathrm{cam}}$ on a grid ($\Delta t = 0.05\ \mathrm{s}$, $\Delta\psi = 1^\circ$, max turn rate $80^\circ/\mathrm{s}$):

1. **Dynamic Program (`--objective find`, default):** Augments the DP state to $(b, h)$, where $h \in \{0,\dots,359\}$ is discrete heading and $b \in [0, 60]$ counts consecutive blind steps with no findable gate in the tilted camera FOV (requiring robustness across $\pm 6^\circ$). Blind steps incur a convex penalty beyond $0.25\ \mathrm{s}$ ($k_{\mathrm{gap}} = 5$):

$$
C_{\mathrm{blind}}(b) = 5.0 + 10.0\,\max(0,\ b - k_{\mathrm{gap}}).
$$

   *(Alternative `--objective face` minimizes heading error to the next gate for `face_gate` twin tables.)*

2. **Whittaker Smoother (`yaw_se3.py:318-340`):** Unwraps the DP heading sequence $\mathbf{z}$, pins initial launch samples ($W_{ii} = 10^6$, else $1$), and solves:

$$
(W + \lambda D_2^T D_2)\,\mathbf{x} = W\mathbf{z}, \qquad (D_2)_{i,\cdot} = \frac{[1,\ -2,\ 1]}{\Delta t^2},
$$

   increasing $\lambda \leftarrow 1.5\lambda$ from $10^{-6}$ until $\max |D_2 \mathbf{x}| \le 100^\circ/\mathrm{s^2}$, then extracts $(\psi, \dot{\psi}, \ddot{\psi})$.

---

## 3. Differential Flatness with Rotor Drag (`flatness`)

### 3.1 Exact Faessler et al. (2018) Mapping + Quadratic Drag

Following Faessler, Franchi & Scaramuzza (2018, Eqs. 7–30) extended with quadratic fuselage drag $k_q$ (`flatness.cpp:23-87`), transform the NED flat outputs $(\mathbf{v}, \mathbf{a}, \mathbf{j}, \mathbf{s}, \psi, \dot{\psi}, \ddot{\psi})$ into the $z$-up frame via $C = \operatorname{diag}(1,-1,-1)$ with $\mathbf{z}_W = [0, 0, 1]^T$.

**Step 1 — Quadratic Drag & Time Derivatives:** With $v_2 = \|\mathbf{v}\|^2 + 10^{-12}$, $v_n = \sqrt{v_2}$, $\dot{s}_v = (\mathbf{v}\cdot\mathbf{a})/v_n$, and $\ddot{s}_v = \big((\|\mathbf{a}\|^2 + \mathbf{v}\cdot\mathbf{j})v_2 - (\mathbf{v}\cdot\mathbf{a})^2\big)/(v_2 v_n)$:

$$
\mathbf{f}_q = k_q v_n \mathbf{v}, \qquad \dot{\mathbf{f}}_q = k_q(\dot{s}_v \mathbf{v} + v_n \mathbf{a}), \qquad \ddot{\mathbf{f}}_q = k_q(\ddot{s}_v \mathbf{v} + 2\dot{s}_v \mathbf{a} + v_n \mathbf{j}).
$$

**Step 2 — Desired Attitude $R$ and Collective Thrust $c$:** Define horizontal heading basis $\mathbf{x}_C = [\cos\psi, \sin\psi, 0]^T$, $\mathbf{y}_C = [-\sin\psi, \cos\psi, 0]^T$, and drag-shifted acceleration vectors:

$$
\boldsymbol{\alpha} = \mathbf{a} + g\mathbf{z}_W + d_x \mathbf{v} + \mathbf{f}_q, \qquad \boldsymbol{\beta} = \mathbf{a} + g\mathbf{z}_W + d_y \mathbf{v} + \mathbf{f}_q,
$$

$$
\mathbf{x}_B = \frac{\mathbf{y}_C \times \boldsymbol{\alpha}}{\|\mathbf{y}_C \times \boldsymbol{\alpha}\|}, \qquad \mathbf{y}_B = \frac{\boldsymbol{\beta} \times \mathbf{x}_B}{\|\boldsymbol{\beta} \times \mathbf{x}_B\|}, \qquad \mathbf{z}_B = \mathbf{x}_B \times \mathbf{y}_B,
$$

$$
R_{\mathrm{up}} = [\mathbf{x}_B,\ \mathbf{y}_B,\ \mathbf{z}_B], \qquad c = \mathbf{z}_B \cdot (\mathbf{a} + g\mathbf{z}_W + d_z \mathbf{v} + \mathbf{f}_q).
$$

Notice that when $d_x = d_y = d_z = k_q = 0$, this reduces identically to Mellinger & Kumar (2011) ($\mathbf{z}_B = (\mathbf{a} + g\mathbf{z}_W)/\|\mathbf{a} + g\mathbf{z}_W\|$). When $d_x, d_y > 0$, the required tilt tilts *further* forward into the airstream so thrust cancels rotor blade-flapping drag without steady-state position error.

**Step 3 — Feedforward Body Rates $\boldsymbol{\omega}$:** Let $v_x = \mathbf{x}_B\cdot\mathbf{v}$, $v_y = \mathbf{y}_B\cdot\mathbf{v}$, $v_z = \mathbf{z}_B\cdot\mathbf{v}$, and $\gamma_{yz} = \|\mathbf{y}_C \times \mathbf{z}_B\|$. Differentiating the translational dynamics and heading constraint yields the exact $3\times 3$ linear system $A\boldsymbol{\omega}_{\mathrm{up}} = \mathbf{b}$ (`flatness.cpp:57-65`):

$$
\begin{bmatrix}
0 & c - (d_z - d_x)v_z & -(d_x - d_y)v_y \\
c + (d_y - d_z)v_z & 0 & (d_x - d_y)v_x \\
0 & -\mathbf{y}_C \cdot \mathbf{z}_B & \gamma_{yz}
\end{bmatrix}
\begin{bmatrix} \omega_x \\ \omega_y \\ \omega_z \end{bmatrix}
=
\begin{bmatrix}
\mathbf{x}_B \cdot (\mathbf{j} + \dot{\mathbf{f}}_q) + d_x (\mathbf{x}_B \cdot \mathbf{a}) \\
-\mathbf{y}_B \cdot (\mathbf{j} + \dot{\mathbf{f}}_q) - d_y (\mathbf{y}_B \cdot \mathbf{a}) \\
\dot{\psi}\,(\mathbf{x}_C \cdot \mathbf{x}_B)
\end{bmatrix}.
$$

**Step 4 — Thrust Rate $\dot{c}$ and Angular Acceleration $\dot{\boldsymbol{\omega}}$:** With $W = [\boldsymbol{\omega}_{\mathrm{up}}]_\times$ (`flatness.cpp:68-77`):

$$
\dot{c} = \mathbf{z}_B \cdot (\mathbf{j} + \dot{\mathbf{f}}_q) + \omega_x(d_y - d_z)v_y + \omega_y(d_z - d_x)v_x + d_z(\mathbf{z}_B \cdot \mathbf{a}),
$$

$$
\boldsymbol{\xi} = R_{\mathrm{up}}(W^2 D + D W^2 + 2 W D W^T) R_{\mathrm{up}}^T \mathbf{v} + 2 R_{\mathrm{up}}(W D + D W^T) R_{\mathrm{up}}^T \mathbf{a} + R_{\mathrm{up}} D R_{\mathrm{up}}^T \mathbf{j},
$$

$$
A\dot{\boldsymbol{\omega}}_{\mathrm{up}} = \begin{bmatrix}
\mathbf{x}_B \cdot (\mathbf{s} + \ddot{\mathbf{f}}_q) - 2\dot{c}\omega_y - c\omega_x\omega_z + \mathbf{x}_B \cdot \boldsymbol{\xi} \\
-\mathbf{y}_B \cdot (\mathbf{s} + \ddot{\mathbf{f}}_q) - 2\dot{c}\omega_x + c\omega_y\omega_z - \mathbf{y}_B \cdot \boldsymbol{\xi} \\
\ddot{\psi}(\mathbf{x}_C \cdot \mathbf{x}_B) + 2\dot{\psi}\omega_z(\mathbf{x}_C \cdot \mathbf{y}_B) - 2\dot{\psi}\omega_y(\mathbf{x}_C \cdot \mathbf{z}_B) - \omega_x\omega_y(\mathbf{y}_C \cdot \mathbf{y}_B) - \omega_x\omega_z(\mathbf{y}_C \cdot \mathbf{z}_B)
\end{bmatrix}.
$$

Finally, map back to NED/FRD: $R = C R_{\mathrm{up}} C$, $\boldsymbol{\omega} = C\boldsymbol{\omega}_{\mathrm{up}}$, $\dot{\boldsymbol{\omega}} = C\dot{\boldsymbol{\omega}}_{\mathrm{up}}$. Because Betaflight executes the inner 4 kHz PID torque loop, `Se3Tracker::step` consumes $(R, c, \boldsymbol{\omega})$ and leaves torque generation to the FC.

??? note "Full Derivation: Differential Flatness Body-Rate System $A\boldsymbol{\omega} = \mathbf{b}$ (Faessler et al. 2018)"
    Starting from the $z$-up translational dynamics $\mathbf{a} + g\mathbf{z}_W + \mathbf{f}_q = c\mathbf{z}_B - R D R^T \mathbf{v}$:

    1. **Attitude axes ($\mathbf{x}_B, \mathbf{y}_B, \mathbf{z}_B$):** Rearranging yields $\mathbf{a} + g\mathbf{z}_W + d_x\mathbf{v} + \mathbf{f}_q = c\mathbf{z}_B + R(d_x I_3 - D)R^T\mathbf{v}$. Because the $x_B$-component of $(d_x I_3 - D)$ is zero, $\boldsymbol{\alpha} = \mathbf{a} + g\mathbf{z}_W + d_x\mathbf{v} + \mathbf{f}_q$ lies entirely in the $(\mathbf{y}_B, \mathbf{z}_B)$ plane (orthogonal to $\mathbf{x}_B$). Combined with the heading constraint $\mathbf{y}_C \cdot \mathbf{x}_B = 0$, $\mathbf{x}_B$ must be orthogonal to both $\mathbf{y}_C$ and $\boldsymbol{\alpha}$, giving $\mathbf{x}_B = (\mathbf{y}_C \times \boldsymbol{\alpha})/\|\mathbf{y}_C \times \boldsymbol{\alpha}\|$. Identically, $\boldsymbol{\beta} = \mathbf{a} + g\mathbf{z}_W + d_y\mathbf{v} + \mathbf{f}_q$ has zero $\mathbf{y}_B$-component, so $\mathbf{y}_B = (\boldsymbol{\beta} \times \mathbf{x}_B)/\|\boldsymbol{\beta} \times \mathbf{x}_B\|$ and $\mathbf{z}_B = \mathbf{x}_B \times \mathbf{y}_B$.
    2. **Differentiating translational dynamics (rows 1 & 2 of $A\boldsymbol{\omega} = \mathbf{b}$):** Differentiating $\mathbf{a} + \mathbf{f}_q = c\mathbf{z}_B - g\mathbf{z}_W - R D R^T \mathbf{v}$ using $\dot{R} = R[\boldsymbol{\omega}]_\times$ and $\dot{\mathbf{z}}_B = \omega_y \mathbf{x}_B - \omega_x \mathbf{y}_B$:

        $$
        \mathbf{j} + \dot{\mathbf{f}}_q = \dot{c}\mathbf{z}_B + c(\omega_y\mathbf{x}_B - \omega_x\mathbf{y}_B) - R([\boldsymbol{\omega}]_\times D + D[\boldsymbol{\omega}]_\times^T)R^T\mathbf{v} - R D R^T\mathbf{a}.
        $$

        Projecting onto $\mathbf{x}_B$ (where $\mathbf{x}_B^T R = \mathbf{e}_1^T$) and noting $\mathbf{e}_1^T([\boldsymbol{\omega}]_\times D - D[\boldsymbol{\omega}]_\times)\mathbf{v}_B = (d_z - d_x)\omega_y v_z + (d_x - d_y)\omega_z v_y$ produces Row 1:

        $$
        \big(c - (d_z - d_x)v_z\big)\omega_y - (d_x - d_y)v_y\omega_z = \mathbf{x}_B\cdot(\mathbf{j} + \dot{\mathbf{f}}_q) + d_x(\mathbf{x}_B\cdot\mathbf{a}).
        $$

        Projecting onto $-\mathbf{y}_B$ produces Row 2 identically:

        $$
        \big(c + (d_y - d_z)v_z\big)\omega_x + (d_x - d_y)v_x\omega_z = -\mathbf{y}_B\cdot(\mathbf{j} + \dot{\mathbf{f}}_q) - d_y(\mathbf{y}_B\cdot\mathbf{a}).
        $$

    3. **Differentiating the heading constraint (row 3):** Differentiating $\mathbf{y}_C \cdot \mathbf{x}_B = 0$ with $\dot{\mathbf{y}}_C = -\dot{\psi}\mathbf{x}_C$ and $\dot{\mathbf{x}}_B = \omega_z \mathbf{y}_B - \omega_y \mathbf{z}_B$ yields:

        $$
        (-\mathbf{y}_C\cdot\mathbf{z}_B)\omega_y + (\mathbf{y}_C\cdot\mathbf{y}_B)\omega_z = \dot{\psi}(\mathbf{x}_C\cdot\mathbf{x}_B),
        $$

        where $\mathbf{y}_C\cdot\mathbf{y}_B = \|\mathbf{y}_C \times \mathbf{z}_B\| = \gamma_{yz}$ because $\mathbf{y}_C \perp \mathbf{x}_B$. Differentiating one order further yields $A\dot{\boldsymbol{\omega}} = \mathbf{b}_d$ with the exact same coefficient matrix $A$.

### 3.2 Singularity-Free Inverted Flatness (`flat_ref_continuous`)

When flying inverted maneuvers such as a Split-S (`--allow-inverted --full-att`), the upright heading basis $\mathbf{y}_C \times \boldsymbol{\alpha}$ passes through a singularity whenever $\boldsymbol{\alpha} \parallel \mathbf{y}_C$ (90° pitch/roll). Two mechanisms remove this singularity:

1. **Offline 28-column Full-Attitude Tables (`build_full_attitude`, `course_traj.cpp:115-187`):** Transports $R_k$ along the trajectory via minimal $S^2$ alignment `align_vec(b3_prev, b3)` across 3 fixed-point drag iterations. While upright ($b_{3,z} > 0.08$), $\mathbf{b}_1$ blends smoothly toward the horizontal heading at rate $\le 6.0\ \mathrm{rad/s}$ weighted by cubic smoothstep $w^2(3-2w)$; across inverted crests ($b_{3,z} \le 0.08$), heading lock releases cleanly into pure $S^2$ parallel transport. Feedforward rates are extracted directly on $SO(3)$ via $\boldsymbol{\omega}_{\mathrm{ref},k} = \frac{1}{2\Delta t}\log_{SO(3)}(R_{k-1}^T R_{k+1})$.
2. **Online Continuous Fallback (`flat_ref_continuous`, `flatness.cpp:89-137`):** Directly in NED/FRD, solves $\mathbf{F} = g\mathbf{e}_3 - \mathbf{a} - R D R^T \mathbf{v} - k_q\|\mathbf{v}\|\mathbf{v}$, $c = \|\mathbf{F}\|$, transports $R_{\mathrm{prev}}$ onto $\mathbf{F}/c$, and differentiates $c\mathbf{b}_3 = \mathbf{F}$ with $\dot{\mathbf{b}}_3 = \omega_y \mathbf{b}_1 - \omega_x \mathbf{b}_2$ and $c_{\mathrm{eff}} = \max(c, c_{\min}, 10^{-6})$:

$$
\dot{\mathbf{F}} = -\mathbf{j} - \dot{\mathbf{f}}_q - R D R^T \mathbf{a}, \qquad \omega_x = -\frac{\mathbf{b}_2 \cdot \dot{\mathbf{F}}}{c_{\mathrm{eff}}}, \qquad \omega_y = \frac{\mathbf{b}_1 \cdot \dot{\mathbf{F}}}{c_{\mathrm{eff}}}, \qquad \omega_z = \dot{\psi}.
$$

---

## 4. SE(3) Position Controller & Latency Prediction (`se3_tracker`, `guidance`)

### 4.1 Open-Loop Command-History Latency Prediction

To compensate for estimator, serial MSP, and motor actuation lag (`predict_s = 0.03 s`), `Se3Tracker::step` forward-integrates the ring buffer of previously transmitted commands $\{(\delta t_k, c_k, \boldsymbol{\omega}_k)\}$ starting from the current ESKF state $(\mathbf{p}_{\mathrm{meas}}, \mathbf{v}_{\mathrm{meas}}, R_{\mathrm{meas}})$ (`se3_tracker.cpp:191-206`):

$$
\mathbf{a}_k = g\mathbf{e}_3 - c_k R\mathbf{e}_3 - R D R^T \mathbf{v} - k_q\|\mathbf{v}\|\,\mathbf{v},
$$

$$
\mathbf{p} \leftarrow \mathbf{p} + \delta t_k \mathbf{v} + \frac{1}{2}\delta t_k^2 \mathbf{a}_k, \qquad \mathbf{v} \leftarrow \mathbf{v} + \delta t_k \mathbf{a}_k, \qquad R \leftarrow R \exp([\boldsymbol{\omega}_k \delta t_k]_\times).
$$

If throttle is clipped by `max_throttle` or slew limiting, `Guidance::command_se3` overwrites `sent.back().c` with the *actual* achieved thrust ratio so the predictor never assumes uncommanded thrust (`guidance.cpp:191-192`).

### 4.2 Bounded-Lead Maneuver Regulation

Instead of blind open-loop wall-clock playback (which builds huge error after a disturbance), `Se3Tracker` projects the predicted position onto the trajectory within a local window $[-0.5\ \mathrm{s}, +1.5\ \mathrm{s}]$ to find closest time $t_{\mathrm{proj}}$, then advances reference time monotonically with a bounded lead (`lead_s = 0.3 s`; Hauser & Hindman 1995, `se3_tracker.cpp:210-220`):

$$
t_{\mathrm{ref}} \leftarrow \max\!\Big(t_{\mathrm{ref}},\ \min\big(t_{\mathrm{ref}} + \Delta t,\ T_{\mathrm{dur}},\ t_{\mathrm{proj}} + \text{lead\_s}\big)\Big).
$$

Reference lookups apply distinct feedforward lead offsets (`t_p = t_ref + predict_s`): tracking errors read $\mathbf{x}_e = \text{ref}(t_p)$, attitude/acceleration reads $\mathbf{x} = \text{ref}(t_p + \text{ff\_lead\_s})$ (`0.05 s`), yaw reads $\text{ref}(t_p + \text{ff\_lead\_yaw\_s})$ (`0.15 s`), and collective thrust reads $\mathbf{x}_t = \text{ref}(t_p + \text{ff\_lead\_thrust\_s})$ (`0.10 s`).

### 4.3 Norm-Capped Errors, Goodarzi Integral & Desired Specific Thrust

Position and velocity errors are direction-preserving norm-capped (`e_x_max = 0.5 m`, `e_v_max = 1.0 m/s`) so large transients never saturate attitude wildly (`se3_tracker.cpp:19-22, 248-260`):

$$
\mathbf{e}_x = \mathbf{p} - \mathbf{p}_{\mathrm{ref}}, \qquad \mathbf{e}_v = \mathbf{v} - \mathbf{v}_{\mathrm{ref}}, \qquad \bar{\mathbf{e}}_x = \mathbf{e}_x \min\!\left(1, \frac{e_{x,\max}}{\|\mathbf{e}_x\|}\right), \qquad \bar{\mathbf{e}}_v = \mathbf{e}_v \min\!\left(1, \frac{e_{v,\max}}{\|\mathbf{e}_v\|}\right).
$$

A saturated Goodarzi, Lee & Lee (2013) integral state $\mathbf{e}_i$ ($c_1 = 1.0$, per-axis clamp $\pm\sigma = \pm 2.5\ \mathrm{m/s}$) absorbs unmodeled mass, battery, and wind offsets without windup:

$$
\mathbf{e}_i \leftarrow \operatorname{clamp}\!\big(\mathbf{e}_i + \Delta t\,(\bar{\mathbf{e}}_v + c_1 \bar{\mathbf{e}}_x),\ -\sigma,\ +\sigma\big), \qquad \mathbf{a}_{\mathrm{fb}} = -\mathbf{k}_p \odot \bar{\mathbf{e}}_x - \mathbf{k}_v \odot \bar{\mathbf{e}}_v - \mathbf{k}_i \odot \mathbf{e}_i.
$$

The desired NED specific thrust vectors (pointing body-down, opposite desired acceleration) combine feedforward acceleration, feedback, and reference-rotated rotor drag:

$$
\mathbf{F}_{\mathrm{raw}} = g\mathbf{e}_3 - \mathbf{a}_{\mathrm{ref}} - \mathbf{a}_{\mathrm{fb}} - R_{\mathrm{ref}} D R_{\mathrm{ref}}^T \mathbf{v}_{\mathrm{ref}} - k_q\|\mathbf{v}_{\mathrm{ref}}\|\,\mathbf{v}_{\mathrm{ref}},
$$

and analogously $\mathbf{F}_{t,\mathrm{raw}}$ evaluated at the thrust-lead reference $\mathbf{x}_t$.

### 4.4 Upright Tilt Cap vs. Inverted Cone & Lee Thrust Projection

- **Upright Mode (`!allow_inverted`, `se3_tracker.cpp:25-31, 264-272`):** Enforces "thrust direction before magnitude" (Faessler et al. 2017): floors vertical component $F_z \leftarrow \max(F_z, 0.1g)$ and clamps horizontal norm $\|\mathbf{F}_{xy}\| \le F_z \tan(\theta_{\max})$ (`tilt_max = 50 deg`), then projects onto the current body down axis $\mathbf{b}_3$:

$$
c_{\mathrm{cmd}} = \mathbf{F}_t \cdot \mathbf{b}_3.
$$

- **Inverted Mode (`allow_inverted = true`, `se3_tracker.cpp:35-50, 282-298`):** Decomposes $\mathbf{F}_{\mathrm{raw}} = f_{\mathrm{ax}}\mathbf{b}_{3,\mathrm{ref}} + \mathbf{f}_\perp$ around the planned thrust axis $\mathbf{b}_{3,\mathrm{ref}}$, floors $f_{\mathrm{ax}} \ge 0.55g$, and caps $\|\mathbf{f}_\perp\| \le f_{\mathrm{ax}}\tan(\delta_{\max})$ ($\delta_{\max} = 45^\circ$) for smooth attitude direction $\mathbf{F}$. Collective thrust bypasses the cone and applies the exact Lee, Leok & McClamroch (2010, Eq. 15) projection with minimum idle floor:

$$
c_{\mathrm{cmd}} = \max\!\big(\mathbf{F}_{t,\mathrm{raw}} \cdot \mathbf{b}_3,\ c_{\min,\mathrm{inv}}\big), \qquad c_{\min,\mathrm{inv}} = 0.2g.
$$

### 4.5 Smooth Hover-to-Course Handover (`bridge_from` & Integral Warm-Start)

At the `HOVER → COURSE` transition (`guidance.cpp:198-219`, `se3_tracker.cpp:126-171`):

1. **Quintic Bridge:** If the quadcopter is $\ge 0.05\ \mathrm{m}$ or $\ge 2^\circ$ from the table's initial point $\mathbf{x}_0$, `RefTable::bridge_from` prepends a rest-to-rest 4D quintic polynomial over $T = \operatorname{clamp}(\sqrt{5.77 d / 1.85},\ 0.5,\ 2.5)\ \mathrm{s}$ (keeping peak acceleration $\le 1.85\ \mathrm{m/s^2}$, $\le 11^\circ$ tilt) matching $\mathbf{x}_0$'s position, velocity, and acceleration.
2. **Vertical Integral Warm-Start:** Seeds $e_{i,z}$ from the hover controller's ending altitude trim (`alt_int`) so throttle does not step at handover:

$$
e_{i,z} = \operatorname{clamp}\!\left(\frac{g\,\big(\text{thrust\_ratio}(\max(0, u_{\mathrm{hover}} + \text{alt\_int}),\, u_{\mathrm{hover}}) - 1\big)}{k_{i,z}},\ -\sigma,\ +\sigma\right).
$$

---

## 5. Thrust-to-Throttle Mapping & Betaflight `FcThrottlePath` Inversion

### 5.1 Voltage-Compensated Hover Throttle

While airborne ($> 1.0\ \mathrm{s}$ past `liftoff_throttle`), battery voltage is low-pass filtered ($\tau_v = 2.0\ \mathrm{s}$) and scales the calibrated hover stick $u_{\mathrm{ref}}$ at $V_{\mathrm{ref}} = 23.2\ \mathrm{V}$ (`sequencer_core.cpp:187-202`, `control_core.cpp:260-264`):

$$
V_{\mathrm{bat},f} \leftarrow V_{\mathrm{bat},f} + \min\!\left(1, \frac{\Delta t}{\tau_v}\right)(V_{\mathrm{bat}} - V_{\mathrm{bat},f}), \qquad u_{\mathrm{hover}} = \operatorname{clamp}\!\left(u_{\mathrm{ref}}\left(\frac{V_{\mathrm{ref}}}{V_{\mathrm{bat},f}}\right)^{\gamma_v},\ 0.8 u_{\mathrm{ref}},\ 1.25 u_{\mathrm{ref}}\right).
$$

### 5.2 Exact Betaflight 4.4.3 Throttle Path Inversion (`FcThrottlePath`)

In default `fc` mode (`control_core.cpp:168-258`), Sulimo models Betaflight 4.4.3's exact nonlinear throttle chain (`rc.c`, `mixer.c`, `pid.c`) rather than assuming a naive quadratic stick curve:

1. Normalized stick $u \in [0, 1]$ maps to $\mu\text{s} = 1000 + 1000u$, clamped to $[\text{min\_check}, 2000]$ and passed through Betaflight's 12-point integer `throttle_lut(thr_mid, thr_expo)` to obtain $t \in [0, 1]$.
2. Dynamic idle floors $t \leftarrow \max(t, 0.01)$ when `dyn_idle_min_rpm > 0` (setting $\text{low} = 0$, else $\text{low} = \text{idle}$).
3. Betaflight thrust linearization ($TL = \text{thrust\_linear}/100$) applies compensation then per-motor expansion:

$$
\text{tl\_comp}(t) = \frac{t}{1 + (TL - \frac{1}{2}TL^2)(1 - t)^2}, \qquad \text{tl\_apply}(x) = x\big(1 + (1 - x)^2 TL\big),
$$

$$
f_{\mathrm{bf}}(u) = \operatorname{clamp}\!\big(\text{low} + (1 - \text{low})\,\text{tl\_apply}(\text{tl\_comp}(t)),\ \text{low},\ 1\big).
$$

4. Given commanded specific thrust $c_{\mathrm{cmd}}$ and motor thrust exponent $n_{\mathrm{motor}}$ (`2.0` standard, `1.35` in high-speed Split-S), `FcThrottlePath` computes the target collective motor drive:

$$
f_{\mathrm{target}} = f_{\mathrm{bf}}(u_{\mathrm{ref}})\left(\frac{\max(c_{\mathrm{cmd}}, 0)}{g}\right)^{1/n_{\mathrm{motor}}} \frac{u_{\mathrm{hover}}}{u_{\mathrm{ref}}},
$$

   and solves $f_{\mathrm{bf}}(u) = f_{\mathrm{target}}$ on $[u_{\mathrm{idle}}, u_{\max}]$ via **60-iteration bisection** (machine precision), followed by symmetric slew limiting $|u_{\mathrm{out}} - u_{\mathrm{prev}}| \le \text{slew}\cdot\Delta t$.

*(In fallback `square` mode, $u = \operatorname{clamp}(u_{\mathrm{hover}}(\max(c_{\mathrm{cmd}},0)/g)^{1/n}, u_{\mathrm{idle}}, u_{\max})$.)*

---

## 6. Tilt-Prioritized SO(3) Attitude Control, Recovery & Rate Inversion

![Tilt-Prioritized SO(3) Attitude Control and Upright Thrust Cone](../assets/math_tilt_prioritized_so3.svg)

```mermaid
flowchart TB
    F["Desired Thrust Vector F"] --> MODE{"Tilt-Prioritized or<br/>Full-Att / Inverted?"}
    MODE -- "Yes (SO(3) Quaternion)" --> QALIGN["q_des = align(b3_ref -> F/||F||) ⊗ q_ref<br/>q_e = q_meas* ⊗ q_des (q_w >= 0)"]
    QALIGN --> DECOMP["Brescianini &amp; D'Andrea (2018)<br/>q_e = q_e,red ⊗ q_e,yaw"]
    DECOMP --> WFB["w_fb = [2 k_rp r_x, 2 k_rp r_y, 2 k_yaw y_z]"]
    MODE -- "No (Legacy Upright Lee)" --> ER["e_R = 0.5 (R_des^T R - R^T R_des)^v<br/>w_fb = -diag(k_R, k_R, k_Ryaw) e_R"]
    WFB --> SUM["w_des = clamp(R^T R_des w_ref + w_fb, ±w_max)"]
    ER --> SUM
    SUM --> BF["Betaflight RATE Curve Inversion<br/>(rc_rate, srate, expo)"]
    BF --> STICKS["AETR Sticks -> MSP_SET_RAW_RC"]
```

### 6.1 Tilt-Prioritized Quaternion Decomposition (Brescianini & D'Andrea 2018)

When `tilt_prioritized`, `allow_inverted`, or a 28-column `has_att` table is active (`se3_tracker.cpp:280-322`), Sulimo constructs the desired attitude by rotating the reference attitude along the minimal geodesic taking $\mathbf{b}_{3,\mathrm{ref}}$ onto $\mathbf{b}_3 = \mathbf{F}/\|\mathbf{F}\|$ (with an antipodal-safe orthogonal fallback at $180^\circ$):

$$
\mathbf{q}_{\mathrm{des}} = \operatorname{normalize}\!\big(\mathbf{q}_{\mathrm{align}}(\mathbf{b}_{3,\mathrm{ref}}, \mathbf{b}_3) \otimes \mathbf{q}_{\mathrm{ref}}\big), \qquad \mathbf{q}_e = \operatorname{normalize}\!\big(\mathbf{q}_{\mathrm{meas}}^* \otimes \mathbf{q}_{\mathrm{des}}\big) = [q_w, q_x, q_y, q_z]^T,
$$

enforcing shortest-arc sign $q_w \ge 0$ (negating $\mathbf{q}_e$ if $q_w < 0$).

A standard $SO(3)$ error couples large yaw errors into roll/pitch tilt, which destabilizes altitude and gate clearance. Instead, following Brescianini & D'Andrea (2018), $\mathbf{q}_e$ is factored exactly into a **reduced-attitude (tilt) quaternion** $\mathbf{q}_{e,\mathrm{red}}$ (zero body-$z$ component) followed by a pure **yaw quaternion** $\mathbf{q}_{e,\mathrm{yaw}}$:

$$
\mathbf{q}_e = \mathbf{q}_{e,\mathrm{red}} \otimes \mathbf{q}_{e,\mathrm{yaw}}, \qquad n_{wz} = \sqrt{q_w^2 + q_z^2}.
$$

For $n_{wz} > 10^{-6}$ (with $q_w \ge 0$):

$$
\mathbf{q}_{e,\mathrm{red}} = \frac{1}{n_{wz}} \begin{bmatrix} q_w^2 + q_z^2 \\ q_w q_x - q_y q_z \\ q_w q_y + q_x q_z \\ 0 \end{bmatrix} = \begin{bmatrix} n_{wz} \\ r_x \\ r_y \\ 0 \end{bmatrix}, \qquad \mathbf{q}_{e,\mathrm{yaw}} = \frac{1}{n_{wz}} \begin{bmatrix} q_w \\ 0 \\ 0 \\ q_z \end{bmatrix} \implies y_z = \frac{q_z}{n_{wz}},
$$

giving decoupled body-rate feedback and total rate command:

$$
\boldsymbol{\omega}_{\mathrm{fb}} = \begin{bmatrix} 2 k_{rp}\,r_x \\ 2 k_{rp}\,r_y \\ 2 k_{\mathrm{yaw}}\,y_z \end{bmatrix}, \qquad \boldsymbol{\omega}_{\mathrm{des}} = \operatorname{clamp}\!\big(R^T R_{\mathrm{des}}\,\boldsymbol{\omega}_{\mathrm{ref}} + \boldsymbol{\omega}_{\mathrm{fb}},\ -\boldsymbol{\omega}_{\max},\ +\boldsymbol{\omega}_{\max}\big).
$$

At an exact $180^\circ$ flip ($n_{wz} \le 10^{-6}$, $\mathbf{q}_e \approx [0, q_x, q_y, 0]^T$), yaw is unobservable and $\boldsymbol{\omega}_{\mathrm{fb}} = [2 k_{rp} q_x,\ 2 k_{rp} q_y,\ 0]^T$ devotes 100% of control authority to restoring tilt.

*(In legacy upright-only mode without `tilt_prioritized`, Sulimo uses the Lee 2010 matrix error $\mathbf{e}_R = \frac{1}{2}(R_{\mathrm{des}}^T R - R^T R_{\mathrm{des}})^\vee$ with $\boldsymbol{\omega}_{\mathrm{fb}} = -\operatorname{diag}(k_R, k_R, k_{R,\mathrm{yaw}})\,\mathbf{e}_R$.)*

??? note "Full Derivation: Reduced-Attitude vs. Yaw Quaternion Factorization (Brescianini & D'Andrea 2018)"
    We seek unit quaternions $\mathbf{q}_{e,\mathrm{red}} = [r_w, r_x, r_y, 0]^T$ (pure tilt, zero body-$z$ component) and $\mathbf{q}_{e,\mathrm{yaw}} = [y_w, 0, 0, y_z]^T$ (pure yaw about body-$z$) such that $\mathbf{q}_e = \mathbf{q}_{e,\mathrm{red}} \otimes \mathbf{q}_{e,\mathrm{yaw}}$.

    1. **Direct Hamilton product:** Expanding $\mathbf{q}_{e,\mathrm{red}} \otimes \mathbf{q}_{e,\mathrm{yaw}}$ gives:

        $$
        \begin{bmatrix} q_w \\ q_x \\ q_y \\ q_z \end{bmatrix}
        =
        \begin{bmatrix} r_w y_w \\ r_x y_w + r_y y_z \\ r_y y_w - r_x y_z \\ r_w y_z \end{bmatrix}.
        $$

    2. **Solving for $\mathbf{q}_{e,\mathrm{yaw}}$:** From rows 1 and 4, $q_w^2 + q_z^2 = r_w^2(y_w^2 + y_z^2) = r_w^2$, so $r_w = n_{wz} = \sqrt{q_w^2 + q_z^2} > 0$, immediately yielding:

        $$
        y_w = \frac{q_w}{n_{wz}}, \qquad y_z = \frac{q_z}{n_{wz}} = \sin\!\left(\frac{\Delta\psi}{2}\right).
        $$

    3. **Solving for $(r_x, r_y)$:** Right-multiplying $\mathbf{q}_{e,\mathrm{red}} = \mathbf{q}_e \otimes \mathbf{q}_{e,\mathrm{yaw}}^*$ gives:

        $$
        \begin{bmatrix} r_x \\ r_y \end{bmatrix}
        =
        \begin{bmatrix} y_w & -y_z \\ y_z & y_w \end{bmatrix}
        \begin{bmatrix} q_x \\ q_y \end{bmatrix}
        =
        \frac{1}{n_{wz}}
        \begin{bmatrix} q_w q_x - q_y q_z \\ q_w q_y + q_x q_z \end{bmatrix}.
        $$

        One can check $r_w^2 + r_x^2 + r_y^2 = n_{wz}^2 + (q_x^2 + q_y^2) = \|\mathbf{q}_e\|^2 = 1$ and $r_z = (q_z q_w - q_w q_z)/n_{wz} = 0$ identically.
    4. **Rate feedback equivalence:** For small angle errors, $2 r_x \approx \delta\phi$, $2 r_y \approx \delta\theta$, and $2 y_z \approx \delta\psi$, so $\boldsymbol{\omega}_{\mathrm{fb}} = [2 k_{rp} r_x,\, 2 k_{rp} r_y,\, 2 k_{\mathrm{yaw}} y_z]^T$ matches linear PD gains $(k_{rp}, k_{\mathrm{yaw}})$ while remaining globally well-defined and prioritizing tilt over yaw even at large yaw errors.

### 6.2 Gimbal-Lock-Free SO(3) Inverted Recovery (`RateLevel`, `so3_upright_rates`)

Used by the `fc_link_node` stall guard and `HoverController` (`rate_level.hpp:37-56`, `control_core.cpp:102-155`):

1. Compute world-down expressed in body FRD from quaternion $\mathbf{q}$:

$$
\mathbf{d}_b(\mathbf{q}) = R^T \mathbf{e}_3 = \begin{bmatrix} 2(q_x q_z - q_w q_y) \\ 2(q_y q_z + q_w q_x) \\ 1 - 2(q_x^2 + q_y^2) \end{bmatrix}.
$$

2. **Inverted throttle cutoff:** Whenever $d_{b,z} \le 0$ (inverted), throttle is immediately forced to `idle_throttle` so the drone never accelerates into the floor.
3. **Geodesic upright roll/pitch axis:** With tilt angle $\theta = \arccos(\operatorname{clamp}(d_{b,z}, -1, 1))$ and $n_{xy} = \sqrt{d_{b,x}^2 + d_{b,y}^2}$:

$$
(a_x, a_y) = \begin{cases} (-d_{b,y}/n_{xy},\ d_{b,x}/n_{xy}), & n_{xy} > 10^{-6}, \\ (-1,\ 0), & \text{otherwise,} \end{cases} \qquad \boldsymbol{\omega}_{\mathrm{recover}} = \begin{bmatrix} k_p \theta a_x - k_d \omega_{b,x} \\ k_p \theta a_y - k_d \omega_{b,y} \\ -k_d \omega_{b,z} \end{bmatrix}.
$$

When fresh quaternion data shows $d_{b,z} \le 0.05$, `RateLevel` switches automatically from FC Euler leveling to `level_sticks_quat`, avoiding $\pm 90^\circ$ pitch gimbal lock.

### 6.3 Betaflight `RATE` Curve Inversion (`RateCurve`, `RateSticks`)

Sulimo verifies via `MSP_RC_TUNING` that Betaflight is configured to `BETAFLIGHT` rate type (`t[22] == 0`, refusing mismatched rate types; `control_core.cpp:47-98`). With $r_c = \text{rc\_rate}/100$, $\text{ef} = \text{expo}/100$, and $x \in [-1, 1]$:

$$
x_f = x|x|^3 \text{ef} + x(1 - \text{ef}), \qquad \tilde{r}_c = \begin{cases} r_c, & r_c \le 2.0, \\ r_c + 14.54(r_c - 2.0), & r_c > 2.0, \end{cases}
$$

$$
r(x) = \operatorname{clamp}\!\left(\frac{200\,\tilde{r}_c\,x_f}{\operatorname{clamp}(1 - |x|\,\text{srate}/100,\ 0.01,\ 1.0)},\ -\text{rate\_limit},\ +\text{rate\_limit}\right).
$$

For our canonical racing configuration (`expo = 0`, `rc_rate = 55`, `srate = 89`, linear `1000 deg/s`), the inverse is exact in closed form:

$$
|x| = \frac{|\omega^\circ|}{200\,\tilde{r}_c + |\omega^\circ|\,\text{srate}/100},
$$

and for non-zero expo, `stick_for_rate` runs 40-step bisection to $10^{-6}$ tolerance. Finally, FRD body rates map to Betaflight AETR sticks (`control_core.cpp:93-98`, negating $\omega_y$ because forward pitch stick commands nose-down):

$$
\mathbf{u}_{\mathrm{stick}} = \Big[\sigma_0\,x_{\mathrm{roll}}(\omega_x^\circ),\ \sigma_1\,x_{\mathrm{pitch}}(-\omega_y^\circ),\ \sigma_2\,x_{\mathrm{yaw}}(\omega_z^\circ)\Big]^T.
$$

---

## 7. Key Default Parameters & Gains

| Mathematical Symbol | Runtime Parameter / Flag | Default (`runs/course.yaml` / `args.py`) | Split-S (`splits15_25.yaml`) | Source |
|---|---|---|---|---|
| $\mathbf{k}_p$ | `--course-se3-kp` | $[10.0,\ 10.0,\ 12.0]\ \mathrm{s^{-2}}$ | $[10.0,\ 10.0,\ 12.0]$ | `args.py:1020` |
| $\mathbf{k}_v$ | `--course-se3-kv` | $[6.0,\ 6.0,\ 7.0]\ \mathrm{s^{-1}}$ | $[6.0,\ 6.0,\ 7.0]$ | `args.py:1026` |
| $\mathbf{k}_i$, $c_1$, $\sigma$ | `--course-se3-ki`, `int-sigma` | $[0.5,\ 0.5,\ 1.0]\ \mathrm{s^{-3}}$, $1.0$, $2.5\ \mathrm{m/s}$ | Same | `args.py:1028,1065` |
| $k_{rp}$ ($k_R$), $k_{\mathrm{yaw}}$ | `--course-se3-kr`, `k-yaw` | $12.0$, $1.0\ \mathrm{rad/s/rad}$ | $12.0$, $1.0$ | `args.py:1031,1075` |
| $\theta_{\max}$, $\omega_{\max}$ | `tilt-max-deg`, `w-max-dps` | $50^\circ$, $300^\circ/\mathrm{s}$ | Inverted ($45^\circ$ cone), $300^\circ/\mathrm{s}$ | `args.py:1043,1046` |
| $e_{x,\max}$, $e_{v,\max}$ | `e_x_max`, `e_v_max` | $0.5\ \mathrm{m}$, $1.0\ \mathrm{m/s}$ | $0.5\ \mathrm{m}$, $1.0\ \mathrm{m/s}$ | `args.py:1061-1063` |
| $D$, $k_q$ | `--course-se3-drag`, `drag-kq` | $[0.243,\ 0.243,\ 0.0]\ \mathrm{s^{-1}}$, $0.0\ \mathrm{m^{-1}}$ | $[0.18,\ 0.20,\ 0.0]$, $0.0075$ | `args.py:1055-1058` |
| `predict_s`, `ff_lead_{s,yaw,thrust}` | `--course-se3-predict-s` etc. | $0.03,\ 0.05,\ 0.15,\ 0.10\ \mathrm{s}$ | Same | `args.py:1014,1080-1091` |
| $n_{\mathrm{motor}}$, throttle mode | `motor-exp`, `throttle` | $2.0$, `fc` (`FcThrottlePath`) | $1.35$, `fc` | `args.py:1034,1040` |
| Planner $r$, $m$, $r_{\mathrm{prop}}$ | `minsnap`, `--margin`, `--radius` | $r=4$ (pos) / $r=2$ (yaw), $15\%$, $0.27\ \mathrm{m}$ | Same (`--per-seg --full-att`) | `gen_traj.cpp:28-35` |

---

## 8. References

The derivations implemented in `native/control/` draw directly on the following papers and firmware sources:

1. **Mellinger, D., & Kumar, V. (2011).** *Minimum Snap Trajectory Generation and Control for Quadrotors.* IEEE International Conference on Robotics and Automation (ICRA), 2520–2525. *(Differential flatness at $D=0$, minimum-snap objective, hoop-passing keyframes, uniform time scaling.)*
2. **Richter, C., Bry, A., & Roy, N. (2016).** *Polynomial Trajectory Planning for Aggressive Quadrotor Flight in Dense Indoor Environments.* Robotics Research (ISRR 2013), Springer Tracts in Advanced Robotics (STAR), vol. 114, 649–666. *(Unconstrained endpoint-derivative QP, relative segment-time optimization, midpoint collision repair.)*
3. **Faessler, M., Franchi, A., & Scaramuzza, D. (2018).** *Differential Flatness of Quadrotor Dynamics Subject to Rotor Drag for Accurate Tracking of High-Speed Trajectories.* IEEE Robotics and Automation Letters (RA-L), 3(2), 620–626. *(Exact rotor-drag flatness Eqs. 7–30, feedback control Eqs. 31–37, latency compensation.)*
4. **Faessler, M., Falanga, D., & Scaramuzza, D. (2017).** *Thrust Mixing, Saturation, and Body-Rate Control for Accurate Aggressive Quadrotor Flight.* IEEE Robotics and Automation Letters (RA-L), 2(2), 476–482. *(Prioritizing thrust direction over magnitude under tilt/thrust saturation.)*
5. **Lee, T., Leok, M., & McClamroch, N. H. (2010).** *Geometric Tracking Control of a Quadrotor UAV on SE(3).* IEEE Conference on Decision and Control (CDC), 5420–5425. *(Geometric $SO(3)$ attitude error $\mathbf{e}_R$ and body-$z$ thrust projection Eq. 15.)*
6. **Goodarzi, F., Lee, D., & Lee, T. (2013).** *Geometric Nonlinear PID Control of a Quadrotor UAV on SE(3).* European Control Conference (ECC) / IEEE CDC. *(Saturated integral term $\int (\mathbf{e}_v + c_1 \mathbf{e}_x)\,dt$ on $SE(3)$.)*
7. **Brescianini, D., & D'Andrea, R. (2018 / 2020).** *Tilt-Prioritized Quadrocopter Attitude Control.* IEEE Transactions on Control Systems Technology, 28(2), 376–387. *(Reduced-attitude / yaw quaternion factorization $\mathbf{q}_e = \mathbf{q}_{e,\mathrm{red}} \otimes \mathbf{q}_{e,\mathrm{yaw}}$.)*
8. **Hauser, J., & Hindman, R. (1995).** *Maneuver Regulation from Trajectory Tracking: Feedback Linearizable Systems.* IFAC Symposium on Nonlinear Control Systems Design (NOLCOS) / IEEE CDC. *(Path projection and bounded-lead maneuver regulation.)*
9. **Sun, S., Romero, A., Foehn, P., Kaufmann, E., & Scaramuzza, D. (2022).** *A Comparative Study of Nonlinear MPC and Differential-Flatness-Based Control for Quadrotor Agile Flight.* IEEE Transactions on Robotics (T-RO), 38(6), 3357–3373. *(DFBC tracking accuracy on dynamically feasible trajectories.)*
10. **Betaflight Firmware v4.4.3 (`fc/rc.c`, `flight/mixer.c`, `flight/pid.c`).** Exact rate-curve (`applyBetaflightRates`), throttle lookup table, dynamic idle, and thrust linearization (`pidCompensateThrustLinearization`, `pidApplyThrustLinearization`) equations inverted in `native/control/control_core.cpp`.
