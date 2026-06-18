import numpy as np
from scipy.linalg import expm
from numpy import linalg
from numba import njit


N_t = 10


def n_T(omega_c, T):
    coeff = 1.054*10**-2/1.380
    return 1/(np.exp(coeff*omega_c/T) - 1)

def A_vec(t, params):
    """
    Same as the original A_vec, but with explicit spin bath occupation ns.

    Old params:
        omega_c, Delta_0, Delta_1, Temp, omega, lambd, gamma, kappa

    New params:
        omega_c, Delta_0, Delta_1, Temp, omega, lambd, gamma, kappa, ns

    The spin diffusion term is changed from
        kappa / 4
    to
        kappa * (2 * ns + 1) / 4,
    as in the covariance equation of the paper.
    """
    if len(params) == 8:
        omega_c, Delta_0, Delta_1, Temp, omega, lambd, gamma, kappa = params
        ns = 0.0
    elif len(params) == 9:
        omega_c, Delta_0, Delta_1, Temp, omega, lambd, gamma, kappa, ns = params
    else:
        raise ValueError("params must have length 8 or 9")

    Delta = Delta_0 + Delta_1 * np.sin(omega * t)

    G_cav = gamma / 4.0 + gamma * n_T(omega_c, Temp) / 2.0
    G_spin = kappa * (2.0 * ns + 1.0) / 4.0

    return np.array([
        [-gamma, 0, 0, 0, 2*omega_c, 0, 0, 0, 0, 0, G_cav],
        [0, -gamma, 0, 0, -2*omega_c, 0, 0, -4*lambd, 0, 0, G_cav],
        [0, 0, -kappa, 0, 0, 2*Delta, 0, 0, 0, 0, G_spin],
        [0, 0, 0, -kappa, 0, -2*Delta, 0, 0, -4*lambd, 0, G_spin],
        [-omega_c, omega_c, 0, 0, -gamma, 0, -2*lambd, 0, 0, 0, 0],
        [0, 0, -Delta, Delta, 0, -kappa, -2*lambd, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, (-gamma-kappa)/2, omega_c, Delta, 0, 0],
        [0, 0, -2*lambd, 0, 0, 0, -omega_c, (-gamma-kappa)/2, 0, Delta, 0],
        [-2*lambd, 0, 0, 0, 0, 0, -Delta, 0, -(gamma+kappa)/2, omega_c, 0],
        [0, 0, 0, 0, -2*lambd, -2*lambd, 0, -Delta, -omega_c, -(gamma+kappa)/2, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=np.float64)

@njit
def relative_diff(psi_next, psi):
    """
    Efficiently calculate the relative difference of two wavefunctions. (Used in thea adaptive scheme)
    :param psi_next: numpy.array
    :param psi: numpy.array
    :return: float
    """
    return np.linalg.norm(psi_next - psi)/linalg.norm(psi_next)


def single_step_propagation(t, dt, id, params):
    s_5 = 2 ** (1 / 3) / 3 + 2 ** (2 / 3) / 6 + 2 / 3
    s_7 = 1.1746717580894377
    """
    Propagate the wavefunction, saved in self.wavefunction_next, by a single time-step
    :param dt: time-step
    :return: None
    """
    # G = 0.5 * dt * A_vec(t + dt / 2)
    # I = np.eye(G.shape[0])
    # U_step = (I + G) @ np.linalg.inv(I - G)
    if id == 3:
        return expm(dt * A_vec(t + dt / 2, params))
    elif id == 4:
        return (expm(dt * s_5 * A_vec(t + dt, params)/2) @
                expm((1 - s_5) * dt * A_vec(t + (1 - s_5)*dt, params)/2) @
                expm((1 - s_5) * dt * A_vec(t + s_5*dt, params)/2) @
                expm(dt * s_5 * A_vec(t, params)/2))

    elif id == 5:
        return (expm(s_7*s_5*dt*A_vec(t + dt, params)/2) @
                expm(s_7*(1 - s_5)*dt*A_vec(t + (1 - s_5*s_7)*dt, params)/2) @
                expm(s_7*(1 - s_5)*dt*A_vec(t + (1 + s_5*s_7 - s_7)*dt, params)/2) @
                expm((1 - s_7)*s_5*dt*A_vec(t + (1 - s_7)*dt, params)/2) @
                expm((1 - 2*s_7)*(1 - s_5)*dt*A_vec(t + (1 - s_5 - s_7 + 2*s_5*s_7)*dt, params)/2) @
                expm((1 - 2*s_7)*(1 - s_5)*dt*A_vec(t + (s_5 + s_7 - 2*s_5*s_7)*dt, params)/2) @
                expm((1 - s_7)*s_5*dt*A_vec(t + s_7*dt, params)/2) @
                expm(s_7*(1 - s_5)*dt*A_vec(t + s_7*(1 - s_5)*dt, params)/2) @
                expm(s_7*(1 - s_5)*dt*A_vec(t + s_5*s_7*dt, params)/2) @
                expm(s_7*s_5*dt*A_vec(t, params)/2))


def propagate(time_final, id, params):
    """
    Time propagate the wave function saved in self.wavefunction
    :param time_final: until what time to propagate the wavefunction
    :return: self.wavefunction
    """
    e_n = 0.0
    e_n_1 = 0.0
    e_n_2 = 0.0
    previous_dt = time_final/N_t
    dt = previous_dt
    epsilon = 1e-4

    U_next = np.eye(11, dtype=np.float64)
    U_prev = np.eye(11, dtype=np.float64)
    # copy the initial condition into the propagation array self.wavefunction_next
    t = 0
    counter = 0
    while t < time_final:

        ############################################################################################################
        #
        #   Adaptive scheme propagator
        #
        ############################################################################################################

        # propagate the wavefunction by a single dt
        U_step = single_step_propagation(t, dt, id, params)
        U_next = U_step @ U_prev

        e_n = relative_diff(U_next, U_prev)

        while e_n > epsilon:
            # the error is to high, decrease the time step and propagate with the new time step

            dt *= epsilon / e_n
            np.copyto(U_next, U_prev)
            U_step = single_step_propagation(t, dt, id, params)
            U_next = U_step @ U_prev

            e_n = relative_diff(U_next, U_prev)

        # accept the current wave function
        np.copyto(U_prev, U_next)

        # increment time
        t += dt

        ############################################################################################################
        #
        #   Update time step via the Evolutionary PID controller
        #
        ############################################################################################################

        # overwrite the zero values of e_n_1 and e_n_2
        previous_dt = (previous_dt if previous_dt else dt)
        e_n_1 = (e_n_1 if e_n_1 else e_n)
        e_n_2 = (e_n_2 if e_n_2 else e_n)

        # the adaptive time stepping method from
        #   http://www.mathematik.uni-dortmund.de/~kuzmin/cfdintro/lecture8.pdf
        dt *= (e_n_1 / e_n) ** 0.075 * (epsilon / e_n) ** 0.175 * (e_n_1 ** 2 / e_n / e_n_2) ** 0.01

        # the adaptive time stepping method from
        #   https://linkinghub.elsevier.com/retrieve/pii/S0377042705001123
        # dt *= (epsilon ** 2 / e_n / e_n_1 * previous_dt / dt) ** (1 / 12.)

        # update the error estimates in order to go next to the next step
        e_n_2, e_n_1 = e_n_1, e_n
    return U_next

