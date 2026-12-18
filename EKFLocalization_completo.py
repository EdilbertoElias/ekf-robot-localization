"""
TP Kalman filter for mobile robots localization

authors: Goran Frehse, David Filliat, Nicolas Merlinge
Completed version: F, G, observation Jacobian fix, EKF loop, range-only and
angles-only modes, measurement gap (Q6). Parameters are arguments of run().
"""

from math import sin, cos, atan2, pi, sqrt
import matplotlib.pyplot as plt
import numpy as np
seed = 123456
np.random.seed(seed)

import os
try:
    os.makedirs("outputs")
except:
    pass

import sympy as sp


# ---- Simulator class (world, control and sensors) ----

class Simulation:
    def __init__(self, Tf, dt_pred, xTrue, QTrue, xOdom, Map, RTrue, dt_meas, gap=None, noiseSeed=None):
        self.Tf = Tf
        self.dt_pred = dt_pred
        self.nSteps = int(np.round(Tf/dt_pred))
        self.QTrue = QTrue
        self.xTrue = xTrue
        self.xOdom = xOdom
        self.Map = Map
        self.RTrue = RTrue
        self.dt_meas = dt_meas
        self.gap = gap  # Q6: (t_start, t_end) without measurements, or None
        self.noiseSeed = seed if noiseSeed is None else noiseSeed  # seed of the simulated noises (Monte Carlo runs)

    # return true control at step k
    def get_robot_control(self, k):
        # generate  sin trajectory
        u = np.array([[0, 0.025,  0.1*np.pi / 180 * sin(3*np.pi * k / self.nSteps)]]).T
        return u

    # simulate new true robot position
    def simulate_world(self, k):
        dt_pred = self.dt_pred
        u = self.get_robot_control(k)
        self.xTrue = tcomp(self.xTrue, u, dt_pred)
        self.xTrue[2, 0] = angle_wrap(self.xTrue[2, 0])

    # computes and returns noisy odometry
    def get_odometry(self, k):
        # Ensuring random repetability for given k
        np.random.seed(self.noiseSeed*2 + k)

        # Model
        dt_pred = self.dt_pred
        u = self.get_robot_control(k)
        xnow = tcomp(self.xOdom, u, dt_pred)
        uNoise = np.sqrt(self.QTrue) @ np.random.randn(3)
        uNoise = np.array([uNoise]).T
        xnow = tcomp(xnow, uNoise, dt_pred)
        self.xOdom = xnow
        u = u + dt_pred*uNoise
        return xnow, u

    # generate a noisy observation of a random amer
    def get_observation(self, k):
        # Ensuring random repetability for given k
        np.random.seed(self.noiseSeed*3 + k)

        # Model
        if k*self.dt_pred % self.dt_meas == 0:
            t = k*self.dt_pred
            # Q6: no measurement inside the gap
            notValidCondition = self.gap is not None and self.gap[0] <= t <= self.gap[1]
            if notValidCondition:
                z = None
                iFeature = None
            else:
                # original code: randint(0, Map.shape[1] - 1) never picks the last landmark
                # (and fails with a single landmark): the upper bound is exclusive
                iFeature = np.random.randint(0, self.Map.shape[1])
                zNoise = np.sqrt(self.RTrue) @ np.random.randn(2)
                zNoise = np.array([zNoise]).T
                z = observation_model(self.xTrue, iFeature, self.Map) + zNoise
                z[1, 0] = angle_wrap(z[1, 0])
        else:
            z = None
            iFeature = None
        return [z, iFeature]


# ---- Kalman Filter: model functions ----

# evolution model (f)
def motion_model(x, u, dt_pred):
    # x: estimated state (x, y, heading)
    # u: control input or odometry measurement in body frame (Vx, Vy, angular rate)

    xPred = tcomp(x, u, dt_pred)  # predict next state using the motion model
    xPred[2, 0] = angle_wrap(xPred[2, 0])

    return xPred


# observation model (h)
def observation_model(xVeh, iFeature, Map):
    # xVeh: vecule state
    # iFeature: observed amer index
    # Map: map of all amers

    z = np.zeros((2, 1))
    dx = Map[0, iFeature] - xVeh[0, 0]
    dy = Map[1, iFeature] - xVeh[1, 0]
    z[0, 0] = sqrt(dx**2 + dy**2)
    z[1, 0] = angle_wrap(atan2(dy, dx) - xVeh[2, 0])

    return z


# ---- Kalman Filter: Jacobian functions ----

# h(x) Jacobian wrt x
def get_obs_jac(xPred, iFeature, Map):
    # xPred: predicted state
    # iFeature: observed amer index
    # Map: map of all amers

    dx = Map[0, iFeature] - xPred[0, 0]   # xP - x
    dy = Map[1, iFeature] - xPred[1, 0]   # yP - y
    r2 = dx**2 + dy**2
    r = sqrt(r2)

    # d r / d(x, y, theta)   and   d phi / d(x, y, theta)
    jH = np.array([[-dx/r, -dy/r, 0],
                   [dy/r2, -dx/r2, -1]])

    return jH


# f(x,u) Jacobian wrt x
def F(x, u, dt_pred):
    # x: estimated state (x, y, heading)
    # u: control input (Vx, Vy, angular rate)
    # dt_pred: time step

    s, c = sin(x[2, 0]), cos(x[2, 0])
    vx, vy = u[0, 0], u[1, 0]
    Jac = np.array([[1, 0, -(vx*s + vy*c)*dt_pred],
                    [0, 1,  (vx*c - vy*s)*dt_pred],
                    [0, 0, 1]])

    return Jac


# f(x,u) Jacobian wrt w (noise on the control input u)
def G(x, u, dt_pred):
    # x: estimated state (x, y, heading) in ground frame
    # u: control input (Vx, Vy, angular rate) in robot frame
    # dt_pred: time step for prediction

    s, c = sin(x[2, 0]), cos(x[2, 0])
    Jac = np.array([[c*dt_pred, -s*dt_pred, 0],
                    [s*dt_pred,  c*dt_pred, 0],
                    [0, 0, dt_pred]])

    return Jac


# ---- Utils functions ----
# Display error ellipses
def plot_covariance_ellipse(xEst, PEst, axes, lineType):
    """
    Plot one covariance ellipse from covariance matrix
    """

    Pxy = PEst[0:2, 0:2]
    eigval, eigvec = np.linalg.eigh(Pxy)  # symmetric matrix: real eigenvalues

    if eigval[0] >= eigval[1]:
        bigind = 0
        smallind = 1
    else:
        bigind = 1
        smallind = 0

    if eigval[smallind] < 0:
        print('Pb with Pxy :\n', Pxy)
        exit()

    t = np.arange(0, 2 * pi + 0.1, 0.1)
    a = sqrt(eigval[bigind])
    b = sqrt(eigval[smallind])
    x = [3 * a * cos(it) for it in t]
    y = [3 * b * sin(it) for it in t]
    # eigenvectors are the columns of eigvec
    angle = atan2(eigvec[1, bigind], eigvec[0, bigind])
    rot = np.array([[cos(angle), -sin(angle)],
                    [sin(angle), cos(angle)]])
    fx = rot @ (np.array([x, y]))
    px = np.array(fx[0, :] + xEst[0, 0]).flatten()
    py = np.array(fx[1, :] + xEst[1, 0]).flatten()
    axes.plot(px, py, lineType)


# fit angle between -pi and pi
def angle_wrap(a):
    if (a > np.pi):
        a = a - 2 * pi
    elif (a < -np.pi):
        a = a + 2 * pi
    return a


# composes two transformations
def tcomp(tab, tbc, dt):
    assert tab.ndim == 2  # eg: robot state [x, y, heading]
    assert tbc.ndim == 2  # eg: robot control [Vx, Vy, angle rate]
    # dt : time-step (s)

    angle = tab[2, 0] + dt * tbc[2, 0]  # angular integration by Euler

    angle = angle_wrap(angle)
    s = sin(tab[2, 0])
    c = cos(tab[2, 0])
    position = tab[0:2] + dt * np.array([[c, -s], [s, c]]) @ tbc[0:2]  # position integration by Euler
    out = np.vstack((position, angle))

    return out


# ---- Plot of one run (same layout as the original script) ----

def plot_results(res, fname=None, title=None, show=False):
    fig = plt.figure(figsize=(14, 7))
    ax1 = plt.subplot(1, 2, 1)
    ax3 = plt.subplot(3, 2, 2)
    ax4 = plt.subplot(3, 2, 4)
    ax5 = plt.subplot(3, 2, 6)
    Map, times = res["Map"], res["time"]
    hxTrue, hxOdom, hxEst = res["hxTrue"], res["hxOdom"], res["hxEst"]
    hxError, hxVar = res["hxError"], res["hxVar"]

    ax1.plot(Map[0, :], Map[1, :], "*k")
    ax1.plot(hxTrue[0, :], hxTrue[1, :], "-k", label="True")
    ax1.plot(hxOdom[0, :], hxOdom[1, :], "-g", label="Odom")
    ax1.plot(hxEst[0, :], hxEst[1, :], "-r", label="EKF")
    ax1.plot(hxEst[0, -1], hxEst[1, -1], ".r")
    plot_covariance_ellipse(hxEst[:, -1:], 0.5*(res["PEst"] + res["PEst"].T), ax1, "--r")
    ax1.axis([-70, 70, -70, 70])
    ax1.set_aspect("equal")
    ax1.grid(True)
    ax1.legend()
    if title:
        ax1.set_title(title)

    for ax, i, lab in [(ax3, 0, 'x (m)'), (ax4, 1, 'y (m)'), (ax5, 2, r"$\theta$ (rad)")]:
        ax.plot(times, hxError[i, :], 'b')
        ax.plot(times, 3.0 * hxVar[i, :], 'r')
        ax.plot(times, -3.0 * hxVar[i, :], 'r')
        if res.get("gap"):
            ax.axvspan(res["gap"][0], res["gap"][1], color='0.85', zorder=0)
        ax.grid(True)
        ax.set_ylabel(lab)
    ax3.set_title(r'Real error (blue) and 3 $\sigma$ covariances (red)')
    ax5.set_xlabel('time (s)')
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=120)
    if show:
        print("Press Q in figure to finish...")
        plt.show()
    else:
        plt.close(fig)


# =============================================================================
# Main Program
# =============================================================================

def run(Tf=6000, dt_pred=1, dt_meas=1, nLandmarks=30, qFactor=1.0, rFactor=1.0,
        gap=None, mode="both", x0Error=None, Map=None, noiseSeed=None, verbose=False):
    """
    dt_meas : time between two measurement updates (s)            (Q3)
    qFactor : QEst = qFactor * QTrue                               (Q4)
    rFactor : REst = rFactor * RTrue                               (Q5)
    gap     : (t_start, t_end) without measurements, e.g. (2500, 3500)   (Q6)
    nLandmarks : number of landmarks                               (Q7)
    mode    : "both", "range" (range only, Q8) or "bearing" (angles only, Q9)
    x0Error : initial estimation error [dx, dy, dtheta] (None: xEst = xTrue as in the original)
    Map     : landmark map (None: random map of nLandmarks, as in the original)
    noiseSeed : seed of the simulated noises (to repeat a run with other noises)
    """
    np.random.seed(seed)

    # Location of landmarks
    if Map is None:
        Map = 140*(np.random.rand(2, nLandmarks) - 1/2)

    # True covariance of errors used for simulating robot movements
    QTrue = np.diag([0.01, 0.01, 1*pi/180]) ** 2
    RTrue = np.diag([3.0, 3*pi/180]) ** 2

    # Modeled errors used in the Kalman filter process
    QEst = qFactor*np.eye(3, 3) @ QTrue
    REst = rFactor*np.eye(2, 2) @ RTrue

    # initial conditions
    xTrue = np.array([[1, -40, -pi/2]]).T
    xOdom = xTrue
    xEst = xTrue.copy()
    if x0Error is not None:
        xEst = xEst + np.array([x0Error]).T
    PEst = 10 * np.diag([1, 1, (1*pi/180)**2])

    # Init history matrixes
    hxEst = [xEst]
    hxTrue = [xTrue]
    hxOdom = [xOdom]
    hxError = [xEst - xTrue]  # pose error
    hxVar = [np.sqrt(np.diag(PEst).reshape(3, 1))]  # state std dev
    htime = [0]

    # Simulation environment
    simulation = Simulation(Tf, dt_pred, xTrue, QTrue, xOdom, Map, RTrue, dt_meas, gap, noiseSeed)

    # Temporal loop
    for k in range(1, simulation.nSteps):

        # Simulate robot motion
        simulation.simulate_world(k)

        # Get odometry measurements
        xOdom, u_tilde = simulation.get_odometry(k)

        # Kalman prediction (Jacobians taken at the previous estimate)
        A = F(xEst, u_tilde, dt_pred)
        B = G(xEst, u_tilde, dt_pred)
        xPred = motion_model(xEst, u_tilde, dt_pred)  # function f
        PPred = A @ PEst @ A.T + B @ QEst @ B.T

        # Get random landmark observation
        [z, iFeature] = simulation.get_observation(k)

        if z is not None:
            # Predict observation
            zPred = observation_model(xPred, iFeature, Map)

            # get observation Jacobian (taken at the predicted state)
            H = get_obs_jac(xPred, iFeature, Map)

            if mode == "both":
                # compute Kalman gain - with dir and distance
                Innov = z - zPred          # observation error (innovation)
                Innov[1, 0] = angle_wrap(Innov[1, 0])
                R = REst
            elif mode == "range":
                # Compute Kalman gain to use only distance
                Innov = z[0:1] - zPred[0:1]
                H = H[0:1, :]
                R = REst[0:1, 0:1]
            elif mode == "bearing":
                # Compute Kalman gain to use only direction
                Innov = z[1:2] - zPred[1:2]
                Innov[0, 0] = angle_wrap(Innov[0, 0])
                H = H[1:2, :]
                R = REst[1:2, 1:2]
            else:
                raise ValueError(mode)

            S = H @ PPred @ H.T + R
            K = PPred @ H.T @ np.linalg.inv(S)

            # perform kalman update
            xEst = xPred + K @ Innov
            xEst[2, 0] = angle_wrap(xEst[2, 0])

            PEst = (np.eye(3) - K @ H) @ PPred
            PEst = 0.5 * (PEst + PEst.T)  # ensure symetry

        else:
            # there was no observation available
            xEst = xPred
            PEst = PPred

        # store data history
        hxTrue.append(simulation.xTrue)
        hxOdom.append(simulation.xOdom)
        hxEst.append(xEst)
        err = xEst - simulation.xTrue
        err[2, 0] = angle_wrap(err[2, 0])
        hxError.append(err)
        hxVar.append(np.sqrt(np.diag(PEst).reshape(3, 1)))
        htime.append(k*simulation.dt_pred)

    res = dict(Map=Map, time=np.array(htime), hxTrue=np.hstack(hxTrue), hxOdom=np.hstack(hxOdom),
               hxEst=np.hstack(hxEst), hxError=np.hstack(hxError), hxVar=np.hstack(hxVar),
               PEst=PEst, gap=gap)
    res["metrics"] = metrics(res)
    if verbose:
        print(res["metrics"])
    return res


def metrics(res):
    e, s = res["hxError"], res["hxVar"]
    eo = res["hxOdom"] - res["hxTrue"]
    inside = np.abs(e) <= 3*s
    return dict(
        rmse_pos=float(np.sqrt(np.mean(e[0]**2 + e[1]**2))),          # m
        rmse_theta_deg=float(np.degrees(np.sqrt(np.mean(e[2]**2)))),  # deg
        max_pos=float(np.max(np.hypot(e[0], e[1]))),                  # m
        in3s_x=float(100*inside[0].mean()), in3s_y=float(100*inside[1].mean()),
        in3s_theta=float(100*inside[2].mean()),                       # % of time inside +-3 sigma
        mean_sig_pos=float(np.mean(np.hypot(s[0], s[1]))),            # m
        final_odom_err=float(np.hypot(eo[0, -1], eo[1, -1])),         # m
    )


if __name__ == "__main__":
    # change the arguments to answer each question (see run() docstring)
    res = run(verbose=True)
    plot_results(res, 'EKFLocalization.png', show=True)
