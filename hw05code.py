

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

# make output folders
os.makedirs("q1", exist_ok=True)
os.makedirs("q2", exist_ok=True)

# q1a helper stuff

def f(x):
    return np.exp(-50.0 * (x - 0.5)**2)

def analytic_ft(k):
    # Fourier transform of the given function: exp[-50(x-1/2)^2]
    # convention: \hat{f}(k) = \int f(x)e^{-ikx} dx
    return np.sqrt(np.pi / 50.0) * np.exp(-k**2 / 200.0) * np.exp(-1j * k / 2.0)

# q1b

def manual_dft(x_vals):
    N = len(x_vals)
    X = np.zeros(N, dtype=complex)
    for k in range(N):
        total = 0.0j
        for n in range(N):
            total += x_vals[n] * np.exp(-1j * 2.0 * np.pi * k * n / N)
        X[k] = total
    return X

def manual_idft(X_vals):
    N = len(X_vals)
    x = np.zeros(N, dtype=complex)
    for n in range(N):
        total = 0.0j
        for k in range(N):
            total += X_vals[k] * np.exp(1j * 2.0 * np.pi * k * n / N)
        x[n] = total / N
    return x

def make_x_grid(N):
    dx = 1.0 / N
    x = np.arange(N) * dx
    return x, dx

def make_k_grid(N, dx):
    return 2.0 * np.pi * fftfreq(N, d=dx)

def q1b_plot_transforms(savepath="q1/q1b_transform_comparison.png"):
    N_values = [32, 64, 128]

    plt.figure(figsize=(8, 5))

    for N in N_values:
        x, dx = make_x_grid(N)
        y = f(x)

        X_manual = manual_dft(y)
        F_manual = dx * X_manual
        k = make_k_grid(N, dx)

        sort_idx = np.argsort(k)
        k_sorted = k[sort_idx]
        F_sorted = F_manual[sort_idx]

        plt.plot(k_sorted, np.abs(F_sorted), label=f"DFT N={N}")

    k_fine = np.linspace(-400, 400, 4000)
    F_exact = analytic_ft(k_fine)
    plt.plot(k_fine, np.abs(F_exact), "k--", label="Analytical")

    plt.xlabel("k")
    plt.ylabel(r"$|\hat{f}(k)|$")
    plt.title("Manual DFT vs analytical Fourier transform")
    plt.legend()
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()

def q1b_inverse_check(savepath="q1/q1b_inverse_check.png"):
    N_values = [32, 64, 128]

    fig, axes = plt.subplots(len(N_values), 1, figsize=(8, 9), sharex=True)

    for i, N in enumerate(N_values):
        x, dx = make_x_grid(N)
        y = f(x)

        X_manual = manual_dft(y)
        y_back = manual_idft(X_manual)

        axes[i].plot(x, y, "k-", label="Original")
        axes[i].plot(x, y_back.real, "r--", label="Inverse DFT")
        axes[i].set_ylabel("f(x)")
        axes[i].set_title(f"Inverse check, N={N}")
        axes[i].legend()

    axes[-1].set_xlabel("x")
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()

# q1c

def q1c_compare_fft_dft(N=128, savepath="q1/q1c_fft_vs_dft.png"):
    x, dx = make_x_grid(N)
    y = f(x)

    X_manual = manual_dft(y)
    F_manual = dx * X_manual

    X_fft = fft(y)
    F_fft = dx * X_fft

    k = make_k_grid(N, dx)
    sort_idx = np.argsort(k)

    k_sorted = k[sort_idx]
    F_manual_sorted = F_manual[sort_idx]
    F_fft_sorted = F_fft[sort_idx]

    plt.figure(figsize=(8, 5))
    plt.plot(k_sorted, np.abs(F_manual_sorted), label="Manual DFT")
    plt.plot(k_sorted, np.abs(F_fft_sorted), "--", label="FFT")
    plt.xlabel("k")
    plt.ylabel(r"$|\hat{f}(k)|$")
    plt.title(f"Manual DFT vs FFT, N={N}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()

def time_manual_dft_once(N):
    x, dx = make_x_grid(N)
    y = f(x)

    t1 = time.perf_counter()
    manual_dft(y)
    t2 = time.perf_counter()

    return t2 - t1

def time_fft_once(N):
    x, dx = make_x_grid(N)
    y = f(x)

    t1 = time.perf_counter()
    fft(y)
    t2 = time.perf_counter()

    return t2 - t1

def average_runtime(func, N, runs=100):
    times = []
    for _ in range(runs):
        times.append(func(N))
    return np.mean(times)

def q1c_timing_plot(savepath="q1/q1c_timing_plot.png"):
    dft_powers = range(3, 12)
    fft_powers = range(3, 21)

    dft_N = [2**j for j in dft_powers]
    fft_N = [2**j for j in fft_powers]

    dft_times = []
    fft_times = []

    print("Timing manual DFT...")
    for N in dft_N:
        avg_t = average_runtime(time_manual_dft_once, N, runs=100)
        dft_times.append(avg_t)
        print(f"DFT N={N}: {avg_t:.6e} s")

    print("\nTiming FFT...")
    for N in fft_N:
        avg_t = average_runtime(time_fft_once, N, runs=100)
        fft_times.append(avg_t)
        print(f"FFT N={N}: {avg_t:.6e} s")

    plt.figure(figsize=(8, 5))
    plt.loglog(dft_N, dft_times, "o-", label="Manual DFT")
    plt.loglog(fft_N, fft_times, "s-", label="FFT")
    plt.xlabel("N")
    plt.ylabel("Average runtime (s)")
    plt.title("Runtime scaling of DFT and FFT")
    plt.legend()
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()

# q2

def evolve_heat_euler_kspace(N=128, alpha=0.005, dt=0.001, T=5.0):
    x, dx = make_x_grid(N)
    u0 = f(x)
    k = make_k_grid(N, dx)

    X0 = manual_dft(u0)
    U_hat = dx * X0

    steps = int(T / dt)

    u_history = np.zeros((steps + 1, N))
    heat_history = np.zeros(steps + 1)
    t_history = np.linspace(0.0, T, steps + 1)

    u_history[0] = u0
    heat_history[0] = np.sum(u0) * dx

    for n in range(steps):
        U_hat = U_hat * (1.0 - alpha * k**2 * dt)

        X_vals = U_hat / dx
        u = manual_idft(X_vals).real

        u_history[n + 1] = u
        heat_history[n + 1] = np.sum(u) * dx

    return x, t_history, u_history, heat_history

def q2a_heatmap(N=128, alpha=0.005, dt=0.001, T=5.0, savepath="q2/q2a_heatmap.png"):
    x, t, u_hist, heat_hist = evolve_heat_euler_kspace(N=N, alpha=alpha, dt=dt, T=T)

    plt.figure(figsize=(8, 5))
    plt.imshow(
        u_hist,
        aspect="auto",
        origin="lower",
        extent=[x[0], x[-1], t[0], t[-1]]
    )
    plt.colorbar(label="u(x,t)")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title(f"Heat equation solution, alpha={alpha}, dt={dt}")
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()

def q2a_total_heat(N=128, alpha=0.005, dt=0.001, T=5.0, savepath="q2/q2a_total_heat.png"):
    x, t, u_hist, heat_hist = evolve_heat_euler_kspace(N=N, alpha=alpha, dt=dt, T=T)

    plt.figure(figsize=(8, 5))
    plt.plot(t, heat_hist)
    plt.xlabel("t")
    plt.ylabel("Total heat")
    plt.title("Total heat vs time")
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()

def q2b_unstable_heatmap(N=128, alpha=0.05, dt=0.01, T=5.0, savepath="q2/q2b_unstable_heatmap.png"):
    x, t, u_hist, heat_hist = evolve_heat_euler_kspace(N=N, alpha=alpha, dt=dt, T=T)

    plt.figure(figsize=(8, 5))
    
    plt.imshow(
        u_hist,
        aspect="auto",
        origin="lower",
        extent=[x[0], x[-1], t[0], t[-1]]
    )
    
    
    plt.colorbar(label="u(x,t)")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title(f"Heat equation solution, alpha={alpha}, dt={dt}")
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()

def q2b_heat_compare(N=128, T=5.0, savepath="q2/q2b_heat_compare.png"):
    x1, t1, u1, h1 = evolve_heat_euler_kspace(N=N, alpha=0.005, dt=0.001, T=T)
    x2, t2, u2, h2 = evolve_heat_euler_kspace(N=N, alpha=0.05, dt=0.01, T=T)

    plt.figure(figsize=(8, 5))
    plt.plot(t1, h1, label="alpha=0.005, dt=0.001")
    plt.plot(t2, h2, label="alpha=0.05, dt=0.01")
    plt.xlabel("t")
    plt.ylabel("Total heat")
    plt.title("Total heat comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close()

# main

if __name__ == "__main__":
    # q1b
    q1b_plot_transforms()
    q1b_inverse_check()

    # q1c
    q1c_compare_fft_dft(N=128)
    q1c_timing_plot()

    # q2a
    q2a_heatmap(N=128, alpha=0.005, dt=0.001, T=5.0)
    q2a_total_heat(N=128, alpha=0.005, dt=0.001, T=5.0)

    # q2b
    q2b_unstable_heatmap(N=128, alpha=0.05, dt=0.01, T=5.0)
    q2b_heat_compare(N=128, T=5.0)

    print("\nSaved figures:")
    print("q1/q1b_transform_comparison.png")
    print("q1/q1b_inverse_check.png")
    print("q1/q1c_fft_vs_dft.png")
    print("q1/q1c_timing_plot.png")
    print("q2/q2a_heatmap.png")
    print("q2/q2a_total_heat.png")
    print("q2/q2b_unstable_heatmap.png")
    print("q2/q2b_heat_compare.png")