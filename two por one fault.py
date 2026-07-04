import os
import math
import numpy as np
import pandas as pd
from scipy.special import kn
from scipy.signal import savgol_filter, medfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from scipy.stats.qmc import Sobol

OUTPUT_DIR = r"C:\Users\anra\Desktop\tmxx\Buat Kode CEK\Dual Porosity One Fault"
IMG_DIR = os.path.join(OUTPUT_DIR)
DATA_DIR = os.path.join(OUTPUT_DIR, "data")

if not os.path.exists(IMG_DIR): os.makedirs(IMG_DIR)
if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)

# Kalkulasi
def laplace_dual_porosity_fault(s, prm):
    # Dimensionless Wellbore Storage
    Cd = (5.6146 * prm['C']) / (2 * 3.14 * prm['phi'] * prm['ct'] * prm['h'] * prm['rw']**2)
    rD_image = (2.0 * prm['L']) / prm['rw'] 
    
    # Warren & Root Transfer Function f(s)
    omega = prm['omega']
    lam = prm['lambda']
    f_s = (omega * (1 - omega) * s + lam) / ((1 - omega) * s + lam)
    
    arg = np.sqrt(s * f_s)
    
    pwd_res = kn(0, arg) 
    pwd_image = kn(0, arg * rD_image)
    
    pwd_total = pwd_res + pwd_image + prm['S']
    denominator = s * (1.0 + (s * Cd * pwd_total))
    
    return pwd_total / denominator

# Stehfest
def stehfest_inversion(t_vals, prm):
    N = 16
    ln2 = np.log(2.0)
    
    V = np.zeros(N)
    for i in range(1, N + 1):
        k_min = (i + 1) // 2
        k_max = min(i, N // 2)
        for k in range(k_min, k_max + 1):
            num = (k**(N // 2)) * math.factorial(2 * k)
            den = (math.factorial(N // 2 - k) * math.factorial(k) * math.factorial(k - 1) * math.factorial(i - k) * math.factorial(2 * k - i))
            V[i-1] += ((-1)**(N // 2 + i)) * (num / den)

    td_coeff = (0.0002637 * prm['k']) / (prm['phi'] * prm['mu'] * prm['ct'] * prm['rw']**2)
    p_coeff = (141.2 * prm['q'] * prm['B'] * prm['mu']) / (prm['k'] * prm['h'])
    
    p_results = []
    for t in t_vals:
        td = t * td_coeff
        if td < 1e-10:
            p_results.append(0.0)
            continue

        s_base = ln2 / td
        sum_val = sum(V[i-1] * laplace_dual_porosity_fault(i * s_base, prm) for i in range(1, N + 1))
        
        p_psi = s_base * sum_val * p_coeff
        p_results.append(max(0.0, p_psi) if not np.isnan(p_psi) else 0.0)
            
    return np.array(p_results)

# Data Process
def process_pressure_and_derivative(t, p, L_window=0.1):
    p_clean = np.array(p)
    p_clean[p_clean <= 0] = 1e-6 
    
    for i in range(1, len(p_clean)):
        if p_clean[i] <= p_clean[i-1]:
             prev_slope = p_clean[i-1] / t[i-1] if t[i-1] > 0 else 1
             p_clean[i] = p_clean[i-1] + (prev_slope * (t[i] - t[i-1]) * 0.01)

    try:
        if len(p_clean) > 15:
            log_p = np.log(p_clean)
            log_p_smooth = savgol_filter(log_p, 7, 2) 
            p_final = np.exp(log_p_smooth)
            for i in range(1, len(p_final)):
                if p_final[i] <= p_final[i-1]: p_final[i] = p_final[i-1] * 1.00001
        else:
            p_final = p_clean
    except:
        p_final = p_clean

    log_t = np.log(t)
    der = np.zeros_like(p_final)
    dt_avg = np.mean(np.diff(log_t))
    window_idx = int(max(1, L_window / dt_avg))
    
    for i in range(len(t)):
        left_idx = max(0, i - window_idx)
        right_idx = min(len(t) - 1, i + window_idx)
        if right_idx == left_idx: continue
        der[i] = (p_final[right_idx] - p_final[left_idx]) / (log_t[right_idx] - log_t[left_idx])

    der = medfilt(der, 3)
    try:
        if len(der) > 15:
            der = savgol_filter(der, 5, 2) 
    except: pass
        
    return p_final, np.maximum(der, 1e-4)

# Plot
def plot_diagnostic(t, p, d, prm, filename):
    fig = Figure(figsize=(6, 5), dpi=100)
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor('black')
    
    ax.loglog(t, p, '-', color='red', lw=1.5, label='Delta P')
    ax.loglog(t, d, '-', color='green', lw=1.5, label='Derivative')
    
    ax.set_ylim(1e-2, 1e3)
    ax.set_xlim(1e-3, 1e3)
    
    ax.grid(True, which="major", color='#666666', linestyle='-', alpha=0.5)
    ax.grid(True, which="minor", color='#999999', linestyle='-', alpha=0.2)
    
    ax.legend(loc='upper left', fontsize=8)
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Pressure (psi)')
    
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)

# SOBOL SEQUENCE GENERATOR
#Seed 0 for train test seed 1 for f1
def generate_sobol_params(n_samples, seed=8):
    sampler = Sobol(d=7, scramble=True, seed=seed)
    m = int(np.ceil(np.log2(n_samples)))
    samples = sampler.random_base2(m=m)
    samples = samples[:n_samples]
    
    # Setting Parameter
    params_list = []
    for row in samples:
        prm = {
            "k": 100.0 + row[0] * (500.0 - 100.0),       
            "C": 1e-3 * (1e-1/1e-3)**row[1],               
            "S": -2.0 + row[2] * (5.0 - (-2.0)),         
            "omega": 0.05 + row[3] * (0.1 - 0.05),        
            "lambda": 1e-7 * (1e-6/1e-7)**row[4],        
            "L": 200.0 + row[5] * (2000.0 - 200.0),       
            "q": 750,
            "phi": 0.15, "mu": 1.0, "ct": 1e-5, "rw": 0.328, "h": 50.0, "B": 1.2
        }
        params_list.append(prm)
    return params_list

import concurrent.futures
import multiprocessing

def process_sample(args):
    i, prm = args
    base_name = f"DualPoro_Fault_{i:03d}"
    image_filename = f"{base_name}.png"
    
    tmodel = 1000
    t_vals = np.logspace(-3, np.log10(tmodel), 400)
    
    p_raw = stehfest_inversion(t_vals, prm)
    p_clean, d_clean = process_pressure_and_derivative(t_vals, p_raw, L_window=0.1)
    
    df = pd.DataFrame({'time': t_vals, 'delta_p': p_clean, 'derivative': d_clean})
    df.to_csv(os.path.join(DATA_DIR, f"{base_name}.csv"), index=False)
    
    plot_diagnostic(t_vals, p_clean, d_clean, prm, os.path.join(IMG_DIR, image_filename))
    
    return {
        'Image_Name': image_filename,
        'k': prm['k'],
        'S': prm['S'],
        'C': prm['C'],
        'Omega': prm['omega'],
        'Lambda': prm['lambda'],
        'L': prm['L']
    }

def main():
    n_samples = 5
    all_params = generate_sobol_params(n_samples)
    
    print(f"Generating {n_samples} Dual Poro + Fault samples (Stehfest N=16)...")
    print(f"Using Sobol sequence (evenly distributed)")
    
    summary_data = [] 
    
    max_workers = max(1, multiprocessing.cpu_count() - 1)
    print(f"Memulai Multiprocessing dengan {max_workers} CPU cores (Sangat Cepat!)...")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        args_list = [(i, all_params[i]) for i in range(n_samples)]
        
        for result in executor.map(process_sample, args_list):
            summary_data.append(result)
            print(f"   Selesai: {result['Image_Name']}")

    df_summary = pd.DataFrame(summary_data)
    summary_path = os.path.join(OUTPUT_DIR, "Dual Porosity One Fault.csv")
    df_summary.to_csv(summary_path, index=False)
    
    print(f"\nProses Selesai. Summary disimpan di: {summary_path}")

if __name__ == "__main__":
    main()