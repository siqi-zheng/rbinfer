
from scipy.stats import gamma
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from utils import rb_plausible_interval_fixed_b_fast_accurate
import subprocess
import os
import winreg
import numpy as np
from pathlib import Path

def find_rscript() -> str:
    """
    Find Rscript.exe on Windows by checking:
      1. System PATH  (works if R was added to PATH during install)
      2. Windows Registry  HKLM / HKCU  R-core keys
      3. Common default install locations as a last resort
    """
    import shutil

    # ── 1. Try PATH first ──────────────────────────────────────────────────────
    on_path = shutil.which("Rscript")
    if on_path:
        return on_path

    # ── 2. Check Windows Registry for R install location ──────────────────────
    reg_keys = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\R-core\R"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\R-core\R"),
        (winreg.HKEY_CURRENT_USER,  r"SOFTWARE\R-core\R"),
    ]
    for hive, key_path in reg_keys:
        try:
            with winreg.OpenKey(hive, key_path) as key:
                install_path, _ = winreg.QueryValueEx(key, "InstallPath")
                rscript = os.path.join(install_path, "bin", "Rscript.exe")
                if os.path.isfile(rscript):
                    return rscript
        except (FileNotFoundError, OSError):
            continue

    # ── 3. Fallback: scan C:\Program Files\R\ for any installed version ────────
    base_dirs = [
        r"C:\Program Files\R",
        r"C:\Program Files (x86)\R",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\R"),
    ]
    candidates = []
    for base in base_dirs:
        if os.path.isdir(base):
            for version_dir in os.listdir(base):
                rscript = os.path.join(base, version_dir, "bin", "Rscript.exe")
                if os.path.isfile(rscript):
                    candidates.append(rscript)
    if candidates:
        # Pick the latest version (lexicographic sort is fine for R-4.x.y names)
        return sorted(candidates)[-1]

    raise FileNotFoundError(
        "Rscript.exe not found. Make sure R is installed, or add "
        r"'C:\Program Files\R\R-x.y.z\bin' to your system PATH."
    )

def fcci_upper_r(b_max, t_obs, n_sample, conf=0.90,
                 r_script="fcci_upper.R"):

    # Directory containing this Python file
    script_dir = Path(__file__).resolve().parent

    # Resolve R script relative to the Python file
    r_script_path = script_dir / r_script

    if not r_script_path.is_file():
        raise FileNotFoundError(
            f"R script not found: {r_script_path}"
        )

    rscript_exe = find_rscript()
    print(f"Using Rscript: {rscript_exe}")

    result = subprocess.run(
        [
            rscript_exe,
            str(r_script_path),
            str(t_obs),
            str(n_sample),
            str(conf),
            str(b_max),
        ],
        cwd=script_dir,
        capture_output=True,
        text=True,
        check=True,
    )

    return np.fromstring(result.stdout.strip(), sep=",")

def plot_small_number_paradox_side_by_side(b_max, t_obs, alpha_prior, scale_prior, n_samples = [1, 10],
                                           out_path="results/"):
    """
    Plots the small-number paradox (Feldman-Cousins and Plausible Interval upper limits
    as a function of background b) for two different sample sizes: n_sample = 1 and 10.
    The two panels are placed side by side with a consistent style.

    Parameters
    ----------
    b_max : int
        Maximum background value to plot (b = 0, 1, ..., b_max).
    t_obs : float
        Observed total counts (typically 0 when illustrating the downward fluctuation
        paradox with x = 0).
    alpha_prior : float
        Shape parameter of the Gamma prior for the signal rate.
    scale_prior : float
        Scale parameter of the Gamma prior for the signal rate.
    out_path : str
        Directory where the output figure will be saved.
    """
    Path(out_path).mkdir(exist_ok=True)

    # Apply the same rcParams as in the provided example
    plt.rcParams.update({
        "font.family": "serif", "font.size": 14, "axes.labelsize": 16,
        "axes.titlesize": 16, "axes.linewidth": 1.2, "xtick.direction": "in",
        "ytick.direction": "in", "xtick.top": True, "ytick.right": True
    })

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

    colors = {'fc': 'steelblue', 'pl': 'tomato'}

    for ax, n_sample in zip(axes, n_samples):
        # Background values
        b_vals = np.arange(b_max + 1)

        # --- Compute Feldman-Cousins upper limits ---
        # Use your pre-existing vectorized FC builder (t_obs should be 0 for x=0)
        fc_highs = fcci_upper_r(
        b_max=b_max,
        t_obs=t_obs,
        n_sample=n_sample,
        conf=0.90,
        r_script="example3point3.R"
        )
        # --- Compute Plausible Interval upper limits ---
        rb_uppers = np.array([
            rb_plausible_interval_fixed_b_fast_accurate(
                t_obs, alpha_prior, scale_prior, b, n_sample
            )['interval'][1]
            for b in range(b_max + 1)
        ])

        # Check whether all upper bounds are identical
        n_distinct = len(np.unique(rb_uppers))

        print("RB upper bounds:", rb_uppers)
        print("Number of distinct upper bounds:", n_distinct)
        print("All upper bounds identical:", n_distinct == 1)
        pl_highs = rb_uppers

        # Plot FC upper limits
        ax.plot(b_vals, fc_highs, color=colors['fc'], linestyle='--', lw=2,
                label='Feldman-Cousins Upper Limit')
        ax.scatter(b_vals, fc_highs, color=colors['fc'], s=30)

        # Plot Plausible Interval upper limits
        ax.plot(b_vals, pl_highs, color=colors['pl'], lw=2,
                label='Plausible Interval Upper Limit')
        # Optional: also plot lower limits if desired
        # ax.plot(b_vals, pl_lookup[:, 0]/n_sample, color=colors['pl'], linestyle=':')

        # Decoration
        ax.set_xlabel(r"Background $b$")
        ax.set_ylabel(rf"Upper Limit for $\lambda$" if n_sample == 1 else "")
        ax.set_title(rf"$n_{{sample}} = {n_sample}$" + "\n" + rf"(observed $\bar{{x}} = 0$)")
        ax.set_xlim(0, b_max)
        ax.grid(alpha=0.3)
        ax.legend(loc='best', fontsize=10)



    fig.tight_layout()
    out_file = Path(out_path) / "small_number_paradox_side_by_side.png"
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[PLOT] Side-by-side small-number paradox saved to {out_file}")


# Example usage (uncomment and adjust parameters to match your prior):
if __name__ == "__main__":
    SCRIPT_DIR = Path(__file__).resolve().parent
    output_base = SCRIPT_DIR / "output" / "example3.3" 
    output_base.mkdir(parents=True, exist_ok=True)
    plot_small_number_paradox_side_by_side(b_max=15, t_obs=0.0,
                                       alpha_prior=1.0, scale_prior=1.0,
                                       out_path=output_base)
# plot_small_number_paradox(b=15, n_sample=1, t=0, alpha_prior=1.0, scale_prior=1.0)
