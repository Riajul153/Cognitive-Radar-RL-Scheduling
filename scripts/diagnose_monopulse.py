import os, sys
import numpy as np
import yaml
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from scripts.train_sac_masked import make_env
from src.antenna.steering import compute_optimal_phases

config = yaml.safe_load(open(os.path.join(PROJECT_ROOT, "config", "sac_dipole_masked.yaml")))
env = make_env(config)()
arr, mono, bf = env.array, env.monopulse, env.beamformer
hpbw = env.hpbw_rad
k_m = mono.monopulse_slope
print(f"hpbw={np.degrees(hpbw):.3f} deg  k_m={k_m:.3f}  n_elem={arr.n_elements}")

# Rebuild sign masks exactly as the processor does
el_signs = np.ones((arr.n_rows, arr.n_cols)); el_signs[:arr.n_rows//2, :] = -1.0; el_signs = el_signs.flatten()
az_signs = np.ones((arr.n_rows, arr.n_cols)); az_signs[:, :arr.n_cols//2] = -1.0; az_signs = az_signs.flatten()

def uv(t, p): return np.sin(t)*np.cos(p), np.sin(t)*np.sin(p)

thb, phb = np.radians(25), np.radians(30)
bf.set_weights(compute_optimal_phases(arr, thb, phb))
w = bf.get_current_weights()
u_b, v_b = uv(thb, phb)
print(f"beam (25,30)  u_b={u_b:.4f} v_b={v_b:.4f}")
print(f"{'du':>7} {'dv':>7} {'|Sig|^2/N':>10} {'ratio_el':>10} {'ratio_az':>10} "
      f"{'errEl_ang':>10} {'errAz_ang':>10}")
for mag in [0.005, 0.02, 0.05, 0.1, -0.05]:
    for axis in ['u', 'v']:
        du = mag if axis == 'u' else 0.0
        dv = mag if axis == 'v' else 0.0
        u_t, v_t = u_b+du, v_b+dv
        s = u_t**2+v_t**2
        if s >= 1: continue
        th_t = np.arcsin(np.sqrt(s)); ph_t = np.arctan2(v_t, u_t)
        sv = arr.get_steering_vector(th_t, ph_t)
        sig = np.dot(w, sv); sigp = np.abs(sig)**2
        d_el = np.dot(el_signs*w, sv); d_az = np.dot(az_signs*w, sv)
        r_el = np.real(d_el*np.conj(sig))/sigp; r_az = np.real(d_az*np.conj(sig))/sigp
        i_el = np.imag(d_el*np.conj(sig))/sigp; i_az = np.imag(d_az*np.conj(sig))/sigp
        print(f"{du:>7.3f} {dv:>7.3f} Re[el,az]={r_el:>9.4f},{r_az:>9.4f}  "
              f"Im[el,az]={i_el:>9.4f},{i_az:>9.4f}  Im_ang[el,az]={i_el/k_m:>8.4f},{i_az/k_m:>8.4f}")
