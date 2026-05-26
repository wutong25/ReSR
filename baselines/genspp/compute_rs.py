import glob

import numpy as np


def compute_rs(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    rates = []
    counts = []
    original_len = None
    for line in lines:
        if line.startswith("Original:"):
            original = line.split("Original:", 1)[1].strip()
            original_len = len(original.split())
        elif line.startswith("Masked:"):
            selected = line.split("Masked:", 1)[1].strip()
            selected_len = 0 if not selected else len(selected.split())
            counts.append(selected_len)
            if original_len is not None and original_len > 0:
                rates.append(selected_len / original_len)
            original_len = None

    if not counts:
        return None, None, None, None

    s_mean = np.mean(counts)
    s_std = np.std(counts)
    r_mean = np.mean(rates) if rates else np.nan
    r_std = np.std(rates) if rates else np.nan
    return r_mean * 100, s_mean, r_std * 100, s_std


if __name__ == "__main__":
    files = sorted(glob.glob("results/outputs/masks_genspp_toy_benchmark_*.txt"))
    r_vals, s_vals = [], []
    for path in files:
        r, s, _, _ = compute_rs(path)
        if r is not None:
            r_vals.append(r)
            s_vals.append(s)

    if r_vals:
        print(f"R (%): {np.mean(r_vals):.2f} +/- {np.std(r_vals):.2f}")
        print(f"S: {np.mean(s_vals):.2f} +/- {np.std(s_vals):.2f}")
    else:
        print("No valid mask files found.")
