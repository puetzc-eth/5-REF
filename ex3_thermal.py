import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Create img directory if it doesn't exist
img_dir = Path('img')
img_dir.mkdir(exist_ok=True)

# Path to data/ex3 folder
data_dir = Path('data/ex3')

# Function to read spectral data from file
def read_spectrum(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # Find the line where data starts
    data_start = 0
    for i, line in enumerate(lines):
        if '>>>>>Begin Spectral Data<<<<<' in line:
            data_start = i + 1
            break
    
    # Extract data
    wavelengths = []
    intensities = []
    for line in lines[data_start:]:
        parts = line.strip().split()
        if len(parts) == 2:
            try:
                wavelengths.append(float(parts[0]))
                intensities.append(float(parts[1]))
            except ValueError:
                continue
    
    return np.array(wavelengths), np.array(intensities)

# Interference model function: a + b * (1 + cos(4πc/λ - d))
# c is the optical path difference in micrometers
def interference_model(wavelength, a, b, c, d):
    """
    Interference pattern model
    wavelength: in nm
    c: optical thickness in micrometers (2*n*d for n≈1)
    """
    return a + b * (1 + np.cos(4 * np.pi * c * 1000 / wavelength - d))

# Extract temperature from filename
def get_temperature(filename):
    # Format: ausdehnung_T_XX_FLMS...
    parts = filename.split('_')
    for i, part in enumerate(parts):
        if part == 'T' and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                continue
    return None

# Read all files with "ausdehnung" in the name
all_files = sorted(data_dir.glob('*.txt'))
files = [f for f in all_files if 'ausdehnung' in f.name.lower()]

print(f"Found {len(files)} thermal expansion spectra files")

# Extract temperatures and sort
temp_file_pairs = []
for f in files:
    temp = get_temperature(f.name)
    if temp is not None:
        temp_file_pairs.append((temp, f))

temp_file_pairs.sort(key=lambda x: x[0])

temperatures = []
thicknesses = []
thickness_errors = []

# Reference thickness from first measurement (to constrain fitting)
reference_thickness = None

# Process each file
for temp, filepath in temp_file_pairs:
    wavelengths, intensities = read_spectrum(filepath)
    
    # Select wavelength range for fitting (500-700 nm)
    mask = (wavelengths >= 500) & (wavelengths <= 700)
    wl_fit = wavelengths[mask]
    int_fit = intensities[mask]
    
    # Estimate initial parameters
    # Find multiple adjacent maxima to get better estimate
    baseline = np.median(int_fit)
    peaks, _ = find_peaks(int_fit, prominence=100, distance=10, height=baseline)
    
    if len(peaks) >= 3:
        # Use multiple peak pairs to estimate c more robustly
        c_estimates = []
        for i in range(len(peaks) - 1):
            w1 = wl_fit[peaks[i]]
            w2 = wl_fit[peaks[i+1]]
            c_est = abs(0.5 * w1 * w2 / (w2 - w1)) / 1000  # in micrometers
            c_estimates.append(c_est)
        c_guess = np.median(c_estimates)
    elif len(peaks) >= 2:
        w1 = wl_fit[peaks[0]]
        w2 = wl_fit[peaks[1]]
        c_guess = abs(0.5 * w1 * w2 / (w2 - w1)) / 1000
    else:
        c_guess = 8.5 if reference_thickness is None else reference_thickness * 2
    
    # If we have a reference thickness, constrain the guess
    if reference_thickness is not None:
        # Should be close to reference (thermal expansion is small)
        c_guess = reference_thickness * 2
    
    # Initial parameters: a (offset), b (amplitude), c (thickness), d (phase)
    a_guess = np.mean(int_fit)
    b_guess = (np.max(int_fit) - np.min(int_fit)) / 4
    
    # Try multiple fitting strategies
    best_fit = None
    best_residual = np.inf
    
    for phase_guess in [0, np.pi/2, np.pi, 3*np.pi/2]:
        try:
            # Constrain c to reasonable values around the guess
            if reference_thickness is not None:
                bounds = (
                    [a_guess * 0.5, 0, c_guess * 0.95, -2*np.pi],
                    [a_guess * 1.5, b_guess * 5, c_guess * 1.05, 2*np.pi]
                )
            else:
                bounds = (
                    [a_guess * 0.5, 0, c_guess * 0.8, -2*np.pi],
                    [a_guess * 1.5, b_guess * 5, c_guess * 1.2, 2*np.pi]
                )
            
            popt, pcov = curve_fit(
                interference_model,
                wl_fit,
                int_fit,
                p0=[a_guess, b_guess, c_guess, phase_guess],
                bounds=bounds,
                maxfev=10000
            )
            
            # Calculate residual
            fitted = interference_model(wl_fit, *popt)
            residual = np.sum((int_fit - fitted)**2)
            
            if residual < best_residual:
                best_residual = residual
                best_fit = (popt, pcov)
                
        except Exception:
            continue
    
    if best_fit is not None:
        popt, pcov = best_fit
        a, b, c, d = popt
        perr = np.sqrt(np.diag(pcov))
        c_error = perr[2]
        
        thickness = c / 2  # c = 2*n*d, for air n≈1, so d = c/2
        
        # Calculate fit quality
        fitted = interference_model(wl_fit, *popt)
        residuals_fit = int_fit - fitted
        rmse = np.sqrt(np.mean(residuals_fit**2))
        rel_rmse = rmse / np.mean(np.abs(int_fit))
        
        # Use covariance-based error estimate
        thickness_error = c_error / 2
        
        # Set reference thickness from first successful fit
        if reference_thickness is None:
            reference_thickness = thickness
        
        temperatures.append(temp)
        thicknesses.append(thickness)
        thickness_errors.append(thickness_error)
        
        print(f"T = {temp}°C: d = {thickness:.3f} ± {thickness_error:.3f} μm (rel. RMSE: {rel_rmse:.2%})")
        
    else:
        print(f"T = {temp}°C: Fit failed (no convergence)")
        continue

# Convert to arrays
temperatures = np.array(temperatures)
thicknesses = np.array(thicknesses)
thickness_errors = np.array(thickness_errors)

# Identify and remove outliers (57°C measurement)
outlier_mask = np.abs(thicknesses - np.median(thicknesses)) > 0.15  # threshold for outlier
temperatures_clean = temperatures[~outlier_mask]
thicknesses_clean = thicknesses[~outlier_mask]
thickness_errors_clean = thickness_errors[~outlier_mask]

# Linear fit to determine thermal expansion coefficient (with all data)
if len(temperatures) >= 2:
    # Linear fit: d = slope * T + intercept
    coeffs = np.polyfit(temperatures, thicknesses, 1, w=1/thickness_errors)
    slope, intercept = coeffs
    
    # Calculate thermal expansion coefficient
    d0 = np.mean(thicknesses)
    alpha = slope / d0  # in 1/°C or 1/K
    
    # Error estimation
    residuals = thicknesses - (slope * temperatures + intercept)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((thicknesses - np.mean(thicknesses))**2)
    r_squared = 1 - (ss_res / ss_tot)
    
    n = len(temperatures)
    s_y = np.sqrt(ss_res / (n - 2))
    s_x = np.std(temperatures)
    slope_error = s_y / (s_x * np.sqrt(n))
    alpha_error = slope_error / d0

# Linear fit without outlier
if len(temperatures_clean) >= 2:
    coeffs_clean = np.polyfit(temperatures_clean, thicknesses_clean, 1)
    slope_clean, intercept_clean = coeffs_clean
    
    d0_clean = np.mean(thicknesses_clean)
    alpha_clean = slope_clean / d0_clean
    
    residuals_clean = thicknesses_clean - (slope_clean * temperatures_clean + intercept_clean)
    ss_res_clean = np.sum(residuals_clean**2)
    ss_tot_clean = np.sum((thicknesses_clean - np.mean(thicknesses_clean))**2)
    r_squared_clean = 1 - (ss_res_clean / ss_tot_clean)
    
    n_clean = len(temperatures_clean)
    s_y_clean = np.sqrt(ss_res_clean / (n_clean - 2)) if n_clean > 2 else 0
    s_x_clean = np.std(temperatures_clean)
    slope_error_clean = s_y_clean / (s_x_clean * np.sqrt(n_clean)) if n_clean > 2 else 0
    alpha_error_clean = slope_error_clean / d0_clean if n_clean > 2 else 0
    
    print(f"\n=== Thermal Expansion Analysis (without outliers) ===")
    print(f"Linear fit: d(T) = {slope_clean:.6f}·T + {intercept_clean:.4f}")
    print(f"R² = {r_squared_clean:.4f}")
    print(f"Mean thickness d₀ = {d0_clean:.4f} μm")
    print(f"Thermal expansion coefficient α = {alpha_clean*1e6:.2f} ± {alpha_error_clean*1e6:.2f} × 10⁻⁶ K⁻¹")
    print(f"Literature value for Al: α ≈ 23 × 10⁻⁶ K⁻¹")
    print(f"Data points excluded: {np.sum(outlier_mask)}")

# Create plots if we have data
if len(temperatures) >= 2:
    # Create single plot (clean data only)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot clean data without error bars
    if len(temperatures_clean) >= 2:
        ax.plot(temperatures_clean, thicknesses_clean, 'o', color='#08519c', 
                markersize=8, label='Measured (outliers removed)', zorder=3)
        
        # Mark outliers
        if np.sum(outlier_mask) > 0:
            temps_outlier = temperatures[outlier_mask]
            thick_outlier = thicknesses[outlier_mask]
            ax.plot(temps_outlier, thick_outlier, 'x', color='red', 
                    markersize=12, markeredgewidth=2, label='Outlier (excluded)', zorder=3)
        
        # Fit line (clean data)
        temp_fit_clean = np.linspace(temperatures_clean.min(), temperatures_clean.max(), 100)
        thick_fit_clean = slope_clean * temp_fit_clean + intercept_clean
        ax.plot(temp_fit_clean, thick_fit_clean, 'r-', linewidth=2, 
                label=f'Linear fit (R²={r_squared_clean:.4f})', zorder=2)
        
        # 95% confidence interval
        # Calculate prediction interval
        residuals_clean_std = np.std(residuals_clean)
        n_clean = len(temperatures_clean)
        t_val = 1.96  # approximate for 95% CI with large n
        
        # Standard error of prediction
        se_pred = residuals_clean_std * np.sqrt(1 + 1/n_clean + 
                  (temp_fit_clean - np.mean(temperatures_clean))**2 / 
                  np.sum((temperatures_clean - np.mean(temperatures_clean))**2))
        
        # 95% confidence band
        ci_upper = thick_fit_clean + t_val * se_pred
        ci_lower = thick_fit_clean - t_val * se_pred
        
        ax.fill_between(temp_fit_clean, ci_lower, ci_upper, 
                        alpha=0.2, color='red', label='95% confidence interval', zorder=1)
        
        ax.set_xlabel('Temperature [°C]')
        ax.set_ylabel('Thickness [μm]')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add text box with clean results
        textstr_clean = f'α = ({alpha_clean*1e6:.2f} ± {alpha_error_clean*1e6:.2f}) × 10⁻⁶ K⁻¹\n'
        textstr_clean += f'd₀ = {d0_clean:.4f} μm\n'
        textstr_clean += f'Literature (Al): 23 × 10⁻⁶ K⁻¹'
        props = dict(boxstyle='round', facecolor='white', alpha=0.8)
        ax.text(0.02, 0.98, textstr_clean, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(img_dir / 'ex3_thermal_expansion.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nPlot saved to {img_dir}/ex3_thermal_expansion.png")
    
    # Create overlay plot with all spectra
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create color gradient from blue (low temp) to red (high temp)
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(temp_file_pairs)))
    
    for i, (temp, filepath) in enumerate(temp_file_pairs):
        wavelengths, intensities = read_spectrum(filepath)
        
        # Plot in range 400-800 nm
        mask = (wavelengths >= 400) & (wavelengths <= 800)
        ax.plot(wavelengths[mask], intensities[mask], 
                color=colors[i], linewidth=1.5, alpha=0.7, 
                label=f'{temp}°C')
    
    ax.set_xlabel('Wavelength [nm]')
    ax.set_ylabel('Intensity [a.u.]')
    
    # Create custom legend with temperature gradient
    # Only show every 3rd temperature to avoid clutter
    handles, labels = ax.get_legend_handles_labels()
    step = 3
    ax.legend([handles[i] for i in range(0, len(handles), step)],
              [labels[i] for i in range(0, len(labels), step)],
              loc='upper right', fontsize=9, ncol=2)
    
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(img_dir / 'ex3_thermal_spectra_overlay.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Overlay plot saved to {img_dir}/ex3_thermal_spectra_overlay.png")
    
else:
    print("Not enough data points for thermal expansion analysis")
