# %%
import numpy as _np
from sympy import symbols, sympify, lambdify
import scipy.sparse as sprs
from scipy.sparse import linalg
import matplotlib.pyplot as plt


__all__ = [
    'build_A',
    'build_Ae',
    'build_Ai',
    'set_value_bc',
    '_round_sigfig',
    'plot_trace',
]


def build_A(am):
    A = laplacian(am)
    return A


def laplacian(am):
    diag = _np.zeros(am.shape[0], dtype=float)
    _np.add.at(diag, am.row, -am.data[am.col])
    # The following is only needed if am is triu
    # _np.add.at(diag, am.col, -am.data[am.row])
    A = am.copy()
    A.setdiag(diag)
    return A


def build_Ae(am, delta_t, V):
    A = laplacian(am)
    diag = A.diagonal() + V/delta_t
    A.setdiag(diag)
    return A


def build_Ai(am, delta_t, V):
    A = laplacian(am)
    A.data = -1.0*A.data
    diag = A.diagonal() + V/delta_t
    A.setdiag(diag)
    return A


def build_A_weighted(am, delta_t=1.0, V=1.0, f=[0, 0]):
    # f = [0, 0] for steady-state
    # f = [0, 1] for explicit
    # f = [1, 1] for implicit
    # f = [0, 2] for crank-nicolson explicit
    # f = [1, 2] for crank-nicolson implicit
    am = am.copy()
    A = laplacian(am).astype(float)
    A.data = (1 - 2*f[0])*A.data
    diag = A.diagonal() + V/delta_t*f[1]
    A.setdiag(diag)
    return A


def build_b(am):
    b = _np.zeros(shape=am.shape[0], dtype=float)  # Create vector of 0s
    return b


def set_value_bc(A, b, values, locs):
    b[locs] = values  # Put value in RHS
    # Zero rows and cols for given locs
    rows = _np.isin(A.row, locs)
    A.data[rows] = 0
    # Re-add b entries to diagonal of A
    datadiag = A.diagonal()
    datadiag[locs] = _np.ones_like(values)
    A.setdiag(datadiag)
    A.eliminate_zeros()  # Remove 0 entries
    return A, b


def set_rate_bc(b, rates, locs, w=0):
    b[locs] = b[locs]*w + rates*(1-2*w)
    return b


def set_rate_bc_implicit(A, b, rates, locs, V=1.0, delta_t=None):
    b[locs] = -rates
    diag = A.diagonal()
    diag[locs] -= V/delta_t
    A.setdiag(diag)
    return A, b


def set_rate_bc_cn(A, b, rates, locs, V=1.0, delta_t=None):
    b[locs] += -rates
    diag = A.diagonal()
    diag[locs] -= V/delta_t
    A.setdiag(diag)
    return A, b


def get_source_term(f, **kwargs):
    eqn = sympify(f)
    args = {'x': symbols('x')}
    for key in kwargs.keys():
        args[key] = symbols(key)
    r, s1, s2 = _build_func(eqn, **args)

    return {**{"S1": s1, "S2": s2, "R": r}, **kwargs}


def _build_func(eq, **args):
    eq_prime = eq.diff(args['x'])
    s1 = eq_prime
    s2 = eq - eq_prime*args['x']
    EQ = lambdify(args.values(), expr=eq, modules='numpy')
    S1 = lambdify(args.values(), expr=s1, modules='numpy')
    S2 = lambdify(args.values(), expr=s2, modules='numpy')
    return EQ, S1, S2


def eval_source_term(x, S1, S2, R, **kwargs):
    x = np.array(x)+1e-50
    S1_val = S1(x, **kwargs)
    S2_val = S2(x, **kwargs)
    R_val = R(x, **kwargs)
    return S1_val, S2_val, R_val


def set_source_term(A, b, locs, S1, S2, R=None, f=[0, 0]):
    # f = [0, 0] for steady-state
    # f = [0, 1] for explicit
    # f = [1, 1] for implicit
    # f = [0, 2] for crank-nicolson explicit
    # f = [1, 2] for crank-nicolson implicit
    diag = A.diagonal()
    diag[locs] += (1-2*f[0])*S1[locs]
    A.setdiag(diag)
    b[locs] -= (1-2*f[0])*S2[locs]
    return A, b


def get_rate(am, x, locs):
    P12 = _np.vstack((am.row, am.col)).T
    X12 = x[P12]
    g = am.data
    Qt = g*(_np.diff(X12, axis=1)).squeeze()
    Qp = _np.zeros_like(x)
    _np.add.at(Qp, P12[:, 0], -Qt)
    # _np.add.at(Qp, P12[:, 1], -Qt)
    R = Qp[locs]
    return R


def solve(A, b, solver='sp', **kwargs):
    f = globals()["solve_" + solver]
    x = f(A, b, **kwargs)
    return x


def solve_pardiso(A, b, **kwargs):
    x = "<some wrapper code>"
    return x


def solve_sp(A, b, **kwargs):
    x = linalg.spsolve(A=A.tocsr(), b=b, *kwargs)
    return x


def isconverged(A, b, x, tol=1e-10):
    res = get_residual(A, b, x)
    if not sprs.issparse(b):
        b = sprs.coo_matrix(b).T
    res_tol = sprs.linalg.norm(b) * tol
    flag_converged = True if (res <= res_tol) else False
    return flag_converged


def get_residual(A, b, x):
    if not sprs.issparse(x):
        x = sprs.coo_matrix(x).T
    if not sprs.issparse(b):
        b = sprs.coo_matrix(b).T
    res = sprs.linalg.norm(A * x - b)
    return res


def plot_trace(df, locs, *args, ax=None, **kwargs):
    x = list(df.keys())
    if ax is None:
        fig, ax = plt.subplots()
    ax.plot(x, df.T[locs], *args, **kwargs)
    return ax


def _round_sigfig(x, p):
    x = _np.asarray(x)
    x_positive = _np.where(_np.isfinite(x) & (x != 0), _np.abs(x), 10**(p-1))
    mags = 10 ** (p - 1 - _np.floor(_np.log10(x_positive)))
    return _np.round(x * mags) / mags


def solve_reactive(A, b, x0=0, rxns={}, f=[0, 0], maxiter=100, tol=1e-15):
    b_cached = b.copy()
    A_cached = A.copy()
    i = 0
    while i < maxiter:
        b = b_cached.copy()
        A = A_cached.copy()
        for locs, rxn in rxns.items():
            S1, S2, R = eval_source_term(x=x0, **rxn)
            A, b = set_source_term(A=A, b=b, locs=np.array(locs),
                                   S1=S1, S2=S2, f=f)
        x = solve(A=A, b=b, solver=solver)
        r = get_residual(A, b, x)
        if isconverged(A=A, b=b, x=x, tol=tol):
            break
        else:
            x0 = x
            i += 1
    if i == maxiter:
        print(f'Solution not converged after {i} iterations \n',
              f' Current residual is {r}')
    return A, b, x

# %%


if __name__ == '__main__':

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import openpnm as op
    from porespy.visualization import set_mpl_style
    set_mpl_style()

    # Generate network
    pn = op.network.Cubic(shape=[2, 2, 1])
    conns = pn['throat.conns']
    coords = pn['pore.coords']
    conns = np.vstack((conns, np.fliplr(conns)))
    am = op.topotools.conns_to_am(conns=conns, force_triu=False)
    # plotlib.show_plotly(coords, conns, renderer='browser')

    # Define settings
    solver = 'sp'

    # %% Steady-state without reaction
    A = build_A_weighted(am, f=[0, 0])
    b = build_b(A)
    b = set_rate_bc(b=b, rates=1, locs=[0])
    A, b = set_value_bc(A=A, b=b, values=1, locs=[3])
    x = solve(A=A, b=b, solver=solver)
    # print(get_rate(am, x, [0, 1, 2, 3, 4]))
    print(x[:10])
    # plt.imshow(x.reshape([1, 5]))


    # %% Steady-state with reaction
    x0 = np.ones(am.shape[0], dtype=float)
    A = build_A_weighted(am, f=[0, 0])
    b = build_b(A)
    i = 0
    rxn1 = get_source_term(f='k*x**a', k=-1, a=2)
    rxn2 = get_source_term(f='k*x**a', k=1, a=1)
    while True:
        i += 1
        b = set_rate_bc(b=b, rates=1, locs=[0])
        A, b = set_value_bc(A=A, b=b, values=1, locs=[3])
        S1, S2, R = eval_source_term(x=x, **rxn1)
        A, b = set_source_term(A=A, b=b, locs=[1], S1=S1, S2=S2)
        x = solve(A=A, b=b, solver=solver)
        if isconverged(A=A, b=b, x=x, tol=5e-16):
            break
        if i == 10:
            print(f'Convergence not acheived after {i} iterations')
            break
        x0 = x
        A = build_A_weighted(am, f=[0, 0])
        b = build_b(am)
    # print(get_rate(am, x, [0, 1, 2, 3, 4]))
    print(x[:10])
    # plt.imshow(x.reshape([1, 5]))


    # %%  Use solve_reactive
    x0 = np.ones(am.shape[0], dtype=float)
    A = build_A_weighted(am, f=[0, 0])
    b = build_b(A)
    b = set_rate_bc(b=b, rates=1, locs=[0])
    A, b = set_value_bc(A=A, b=b, values=1, locs=[3])
    rxn1 = get_source_term(f='k*x**a', k=-1, a=2)
    rxn2 = get_source_term(f='k*x**a', k=-1, a=1)
    rxns = {(2): rxn1,
            (3): rxn2}
    A, b, x = solve_reactive(A, b, x0, rxns=rxns, tol=5e-16)
    # print(get_rate(am, x, [0, 1, 2, 3, 4]))
    print(x[:10])
    # plt.imshow(x.reshape([1, 5]))


    # %% Declare transient parameters
    t_step = 0.1
    t_step_max = 0.1
    t_init = 0
    t_final = 5
    t_sigfigs = 5
    V = 1.0
    t_print = t_final*t_step


    # %% Do transient explicit
    data_e = pd.DataFrame()
    x = _np.zeros(am.shape[0])
    x[3] = 1.0
    A = build_A(am)
    # A, x = set_value_bc(A=A, b=x, values=1.0, locs=[3])
    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    while t < t_final:
        # if t % t_print == 0:
        #     data_e[t] = x
        data_e[t] = x
        k1 = A*x*t_step
        x = x + k1
        # x[3] = 1.0
        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    data_e = data_e.copy()
    # print(get_rate(am, x, [0, 1, 2, 3, 4]))
    print(x[:10])
    # plt.imshow(x.reshape([1, 5]))


    # %% Do transient two-stage explicit RK (RK2)
    data_rk2 = pd.DataFrame()
    x = _np.zeros(am.shape[0])
    A = build_A(am)
    A, x = set_value_bc(A=A, b=x, values=1.0, locs=[3])
    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    x1 = x
    while t < t_final:
        # if t % t_print == 0:
        #     data_rk2[t] = x1
        data_rk2[t] = x1
        k1 = A*x1*t_step
        k1[3] = 0.0
        k2 = A*(x1 + 0.5*k1)*t_step
        k2[3] = 0.0
        x1 = x1 + k2
        x1[3] = 1.0

        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    # print(get_rate(am, x1, [0, 1, 2, 3, 4]))
    print(x1[:10])
    # plt.imshow(x.reshape([1, 5]))


    # %% Do transient explicit 4th order RK
    data_rk4 = pd.DataFrame()
    x = _np.zeros(am.shape[0])
    A = build_A(am)
    A, x = set_value_bc(A=A, b=x, values=1.0, locs=[3])
    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    x1 = x
    while t < t_final:
        # if t % t_print == 0:
        #     data_rk4[t] = x1
        data_rk4[t] = x1
        k1 = A*x1*t_step
        k1[3] = 0.0
        k2 = A*(x1 + 0.5*k1)*t_step
        k2[3] = 0.0
        k3 = A*(x1 + 0.5*k2)*t_step
        k3[3] = 0.0
        k4 = A*(x1 + 1.0*k3)*t_step
        k4[3] = 0.0
        x1 = x1 + (1/6)*k1 + (1/3)*k2 + (1/3)*k3 + (1/6)*k4
        x1[3] = 1.0
        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    # print(get_rate(am, x1, [0, 1, 2, 3, 4]))
    print(x1[:10])
    # plt.imshow(x.reshape([1, 5]))


    # %% Do adaptive transient explicit 4th order RKF
    tol = 1e-8  # Target accuracy
    data_rkf45 = pd.DataFrame()
    x = np.zeros(am.shape[0])
    A = build_A(am)
    A, x = set_value_bc(A=A, b=x, values=1.0, locs=[3])
    t = 0
    i = 0
    data_rkf45[t] = x
    while t < t_final:
        k1 = A*x*t_step
        k1[3] = 0.0
        k2 = A*(x + 0.25*k1)*t_step
        k2[3] = 0.0
        k3 = A*(x + (3/32)*k1 + (9/32)*k2)*t_step
        k3[3] = 0.0
        k4 = A*(x + (1932/2197)*k1 + (-7200/2197)*k2 + (7296/2197)*k3)*t_step
        k4[3] = 0.0
        k5 = A*(x + (439/216)*k1 + (-8)*k2 + (3680/513)*k3 + (-845/4104)*k4)*t_step
        k5[3] = 0.0
        k6 = A*(x + (-8/27)*k1 + (2)*k2 + (-3544/2565)*k3 + (1859/4104)*k4 + (-11/40)*k5)*t_step
        k6[3] = 0.0
        x_f = x + (16/135)*k1 + (6656/12825)*k3 + (28561/56430)*k4 + (-9/50)*k5 + (2/55)*k6
        x_c = x + (25/216)*k1 + (1408/2565)*k3 + (2197/4104)*k4 + (-1/5)*k5
        x_c[3] = 1.0
        x_f[3] = 1.0
        # s = 0.84*(tol/(np.abs(x_f-x_c)))**0.25
        # Note the CT equation on wikipedia is just xf-xc
        s = 0.9*(tol/(np.abs(x_f-x_c)))**0.2
        t_step_new = min(np.amin(s*t_step), np.inf)
        # t_step_new = min(np.amin(s*t_step), t_step_max)
        if t_step_new >= t_step:
            x = x_f
            i += 1
            t_step = t_step_new
            t = t + t_step
            # if t % t_print == 0:
            #     data_rkf45[t] = x
            data_rkf45[t] = x
        else:
            t_step = t_step_new
    print(x[:10])


    # %%
    P = [0, 1, 2, 3]
    plot_trace(data_e, P, 'o-', label='euler')
    # plot_trace(data_rk2, P, 'o-', label='rk2')
    # plot_trace(data_rk4, P, 'o-', label='rk5')
    # plot_trace(data_rkf45, P, 'o-', label='rkf45_adaptive')
    # plt.xlim([0, 50])
    plt.xlabel('Time [s]')
    plt.ylabel('Concentration $[mol/m^3]$')
    plt.legend()


    # %% Do transient implicit
    data_i = pd.DataFrame()
    b = _np.ones(am.shape[0])*0.0
    x = b  # For printing the first time step
    A = build_A_weighted(am, delta_t=t_step, V=1.0, f=[1, 1])
    c = 1
    A, b = set_value_bc(A=A, b=b, values=c, locs=[3])
    # r = 1.0
    # A, b = set_rate_bc_implicit(A=A, b=b, locs=[1], rates=r, V=1.0, delta_t=t_step)
    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    while t < t_final:
        if i % t_print == 0:
            data_i[t] = x
        x = solve(A=A, b=b, solver=solver)
        b = x*V/t_step
        A, b = set_value_bc(A=A, b=b, values=c, locs=[3])
        # b = set_rate_bc(b=b, locs=[1], rates=r, w=0)
        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    # print(get_rate(am, x, [0, 1, 2, 3, 4]))
    print(x)
    # plt.imshow(x.reshape([1, 5]))


    # %% Use Openpnm with pypardiso solver
    import openpnm as op
    pn = op.network.Cubic(shape=[10, 10, 10])
    pn['pore.volume'] = 1.0
    air = op.phase.Phase(network=pn)
    air['throat.diffusive_conductance'] = 1.0
    fd = op.algorithms.TransientFickianDiffusion(network=pn, phase=air)
    fd.settings['t_initial'] = t_init
    fd.settings['t_final'] = t_final
    fd.settings['t_step'] = t_step
    fd.settings['solver_family'] = 'pypardiso'
    fd.settings['solver_type'] = 'spsolve'
    fd.set_value_BC(pores=4, values=1)
    # fd.set_rate_BC(pores=0, values=1)
    fd.run(x0=0, tspan=[0, 1])
    print(fd.rate(pores=pn.Ps, mode='single'))
    print(fd['pore.concentration'][:10])


    # %% Do transient Crank-Nicolson
    data_cn = pd.DataFrame()
    Ai = build_A_weighted(am, delta_t=t_step, V=1.0, f=[1, 2])
    Ae = build_A_weighted(am, delta_t=t_step, V=1.0, f=[0, 2])
    x = _np.ones(am.shape[0])*0.0  # Set initial conditions
    Ai, x = set_value_bc(A=Ai, b=x, values=1, locs=[3])
    Ae, x = set_value_bc(A=Ae, b=x, values=1, locs=[3])
    b = Ae * x
    # r = -0.5
    # Ai, b = set_rate_bc_cn(b=b, locs=[1], rates=r, A=Ai,
                           # V=1.0, delta_t=t_step)
    # Ae, _ = set_rate_bc_cn(b=np.ones_like(b), locs=[1], rates=r, A=Ae,
                           # V=1.0, delta_t=t_step)
    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    while t < t_final:
        if i % t_print == 0:
            data_cn[t] = x
        x = solve(A=Ai, b=b, solver='sp')
        b = Ae * x
        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    print(get_rate(am, x, [0, 1, 2, 3]))
    print(x)
    # plt.imshow(x.reshape([1, 5]))


    # %%
    plt.figure(1)
    plot_trace(data_cn, 1, '-.', label='cn')
    # plot_trace(data_e, 3, '-o', label='ex')
    plot_trace(data_i, 1, '-x', label='im')
    plt.legend()
    plt.ylim([-0.5, 1.5])


    # %% Do transient explicit with rate BC
    data_e = pd.DataFrame()
    t_step = 0.1
    t_final = 10
    b = _np.ones(am.shape[0])*_np.nan  # Dummy array
    x = _np.ones(am.shape[0])*0.0
    A = build_A_weighted(am, delta_t=t_step, V=1.0, f=[0, 1.0])
    A, x = set_value_bc(A=A, b=x, values=1.0, locs=[3])
    # Hijack set_value_bc function to set off-diagonals to 0
    A, x = set_value_bc(A=A, b=x, values=0.0, locs=[1])
    r = _np.zeros_like(x)
    r[1] = 0.25*t_step
    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    x_old = 0
    while t < t_final:
        if i % t_print == 0:
            data_e[t] = x
            print((x-x_old)/t_step)
        x_old = x.copy()
        b = (A*x) + r
        x = b*t_step/V
        A, x = set_value_bc(A=A, b=x, values=b[1], locs=[1])
        A, x = set_value_bc(A=A, b=x, values=1.0, locs=[3])
        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    print(get_rate(am, x, [0, 1, 2, 3]))
    print(x)
    # plt.imshow(x.reshape([1, 5]))


    # %% Do transient implicit with rate BC
    data_i = pd.DataFrame()
    b = _np.ones(am.shape[0])*0.0
    x = b.copy() # For printing the first time step
    A = build_A_weighted(am, delta_t=t_step, V=1.0, f=[1, 1])
    c = 1
    A, b = set_value_bc(A=A, b=b, values=c, locs=[3])
    r = 1.0
    A, b = set_rate_bc_implicit(A=A, b=b, locs=[1], rates=r,
                                V=1.0, delta_t=t_step)
    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    x_old = x.copy()
    while t < t_final:
        if i % t_print == 0:
            data_i[t] = x
            print((x-x_old)/t_step)
        x_old = x.copy()
        x = solve(A=A, b=b, solver=solver)
        b = x*V/t_step
        A, b = set_value_bc(A=A, b=b, values=c, locs=[3])
        b[1] = -r
        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    print('-'*61)
    print(x)
    print(get_rate(am, x, [0, 1, 2, 3]))
    # plt.imshow(x.reshape([1, 5]))


    # %% Declare transient parameters
    t_step = 0.01
    t_print = 10
    t_init = 0
    t_final = 2
    t_sigfigs = 5
    V = 1.0


    # %% Do transient explicit with reaction
    data_e = pd.DataFrame()
    b = _np.ones(am.shape[0])*0.0
    A = build_A_weighted(am, delta_t=t_step, V=1.0, f=[0, 1])
    A, b = set_value_bc(A=A, b=b, values=1, locs=[3])
    x = b  # Intial conditions

    rxn1 = get_source_term(f='k*x**a', k=-1, a=0)
    rxn2 = get_source_term(f='k*x**a', k=-1, a=1)
    rxns = {(2): rxn1,}

    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    while t < t_final:
        if i % t_print == 0:
            if _np.any(_np.isnan(x)):
                print(f"Exiting loop at {t} due to nans in solution")
                break
            data_e[t] = x
        for locs, rxn in rxns.items():
            S1, S2, R = eval_source_term(x=x, **rxn)
            mask = _np.in1d(_np.arange(x.size), locs)
            S1[~mask] = 0.0
            S2[~mask] = 0.0
            A, b = set_source_term(A=A, b=b, locs=np.array(locs),
                                    S1=S1, S2=S2, f=[0, 1])
            # The following does not work, though I think it should
            # locs = np.array(locs)
            # diag = A.diagonal()
            # diag[locs] += rxn1['k']*x[locs]
            # A.setdiag(diag)
            # S2 = 0
        b = A*x
        x = (b + S2)*t_step/V
        A, x = set_value_bc(A=A, b=x, values=1, locs=[3])
        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    print(x)
    print(get_rate(am, x, [0, 1, 2, 3]))
    # plt.imshow(x.reshape([1, 5]))


    # %% Do transient implicit with reaction
    t_final = 20
    data_i = pd.DataFrame()
    b = _np.ones(am.shape[0])*0.0  # Set initial conditions
    A = build_A_weighted(am, delta_t=t_step, V=1.0, f=[1, 1])
    A, b = set_value_bc(A=A, b=b, values=10, locs=[3])  # Apply boundary conditions
    x = b

    rxn1 = get_source_term(f='k*x**a', k=-1, a=0)
    rxn2 = get_source_term(f='k*x**a', k=-1, a=1)
    rxns = {(2): rxn1,}

    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    while t < t_final:
        if i % t_print == 0:
            if _np.any(_np.isnan(x)):
                print(f"Exiting loop at {t} due to nans in solution")
                break
            data_i[t] = x

        b_cached = b.copy()
        A_cached = A.copy()
        j = 0
        while j < 5:  # Iterate source terms
            b = b_cached.copy()
            A = A_cached.copy()
            for locs, rxn in rxns.items():
                S1, S2, R = eval_source_term(x=x+1e-50, **rxn)
                mask = _np.in1d(_np.arange(x.size), locs)
                S1[~mask] = 0.0
                S2[~mask] = 0.0
                A, b = set_source_term(A=A, b=b, locs=np.array(locs),
                                       S1=S1, S2=S2, f=[1, 1])
            x = solve(A=A, b=b, solver=solver)
            r = get_residual(A, b, x)
            j += 1
            # if isconverged(A=A, b=b, x=x, tol=1.5e-16):
            #     break
            # else:
                # j += 1
        # if j > 0:
            # print(j)
        # if j == 10:
        #     print(f'Solution not converged after {j} iterations \n',
        #           f' Current residual is {r}')
        b = x*V/t_step
        A, b = set_value_bc(A=A, b=b, values=10, locs=[3])
        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    print(x)
    print(get_rate(am, x, [0, 1, 2, 3]))
    # plt.imshow(x.reshape([1, 5]))


    # %% Do transient Crank-Nicolson with reaction
    data_cn = pd.DataFrame()
    Ai = build_A_weighted(am, delta_t=t_step, V=1.0, f=[1, 2])
    Ae = build_A_weighted(am, delta_t=t_step, V=1.0, f=[0, 2])
    b = _np.ones(am.shape[0])*0.0  # Set initial conditions
    Ai, x = set_value_bc(A=Ai, b=b, values=1, locs=[3])
    Ae, x = set_value_bc(A=Ae, b=b, values=1, locs=[3])
    x = b

    rxn1 = get_source_term(f='k*x**a', k=-1, a=0)
    rxn2 = get_source_term(f='k*x**a', k=-1, a=1)
    rxns = {(2): rxn1,}

    t = _round_sigfig(t_init, t_sigfigs)
    i = 0
    x0 = x
    while t < t_final:
        if i % t_print == 0:
            if _np.any(_np.isnan(x)):
                print(f"Exiting loop at {t} due to nans in solution")
                break
            data_cn[t] = x
        Ae_cached = Ae.copy()
        Ai_cached = Ai.copy()
        j = 0
        while j < 5:
            Ai = Ai_cached.copy()
            Ae = Ae_cached.copy()
            for locs, rxn in rxns.items():
                S1, S2, R = eval_source_term(x=x+1e-25, **rxn)
                Ai, b = set_source_term(A=Ai, b=b, locs=np.array(locs),
                                        S1=S1, S2=S2, f=[1, 2])
                S1, S2, R = eval_source_term(x=x0+1e-25, **rxn)
                Ae, b = set_source_term(A=Ae, b=b, locs=np.array(locs),
                                        S1=S1, S2=S2, f=[0, 2])
            b = Ae * x
            x = solve(A=Ai, b=b, solver='sp')
            r = get_residual(Ai, b, x)
            # print(r)
            if isconverged(A=Ai, b=b, x=x, tol=5e-16):
                break
            else:
                j += 1
        if j == 10:
            print(f'Convergence not acheived after {j} iterations')
        x0 = x
        t = _round_sigfig(t + t_step, t_sigfigs)
        i += 1
    print(x)
    print(get_rate(am, x, [0, 1, 2, 3]))
    # plt.imshow(x.reshape([1, 5]))


    # %% Playing with scipy's ivp solvers
    from scipy.integrate import solve_ivp

    data_e = pd.DataFrame()
    b = _np.ones(am.shape[0])*0.0
    A = build_A_weighted(am, delta_t=t_step, V=1.0, f=[0, 0])
    A, b = set_value_bc(A=A, b=b, values=1, locs=[3])
    x = b  # Intial conditions

    def fun(t, y, A):
        x = A*y
        x[3] = 0
        return x

    f = lambda t, y: fun(t, y, A.tocsr())

    a = solve_ivp(fun=f, t_span=[0, 50], y0=x)


    plt.plot(a.t, a.y[0])

























