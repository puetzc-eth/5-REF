import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
from scipy.signal import find_peaks
from scipy.optimize import curve_fit

# Suppress matplotlib warnings
warnings.filterwarnings('ignore', category=UserWarning)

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

# Interference model for curve fitting
def interference_model(wavelength, a, b, c, d):
    """
    Model: I(λ) = a + b(1 + cos(4πc/λ - d))
    a: offset
    b: amplitude
    c: optical thickness (2nd)
    d: phase shift
    """
    return a + b * (1 + np.cos(4 * np.pi * c / wavelength - d))

# Read all polymer_corrected_2 files
files = sorted(data_dir.glob('3_polymer_corrected_2_*.txt'))
nspec = len(files)

print(f"Found {nspec} polymer swelling spectra files")

# Read first file to get wavelength array
wavelengths, _ = read_spectrum(files[0])
n_points = len(wavelengths)

# Create spectrum matrix
SM = np.zeros((n_points, nspec))

# Read all spectra
for i, filepath in enumerate(files):
    _, intensities = read_spectrum(filepath)
    SM[:, i] = intensities

print(f"Data matrix shape: {SM.shape}")

# Optional: Background correction (disabled for corrected data)
background_correction = False
if background_correction:
    bg_spectrum_idx = 0
    bg_spectrum = SM[:, bg_spectrum_idx]
    for i in range(nspec):
        SM[:, i] = SM[:, i] - bg_spectrum

# Optional: Normalization
normalize = False
if normalize:
    for i in range(nspec):
        SM[:, i] = SM[:, i] / np.max(SM[:, i])

# Plot A: All spectra overlaid
fig, ax = plt.subplots(figsize=(10, 6))

# Create color gradient (blue to pink/red for swelling progression)
colors = plt.cm.cool(np.linspace(0, 1, nspec))

for i in range(nspec):
    ax.plot(wavelengths, SM[:, i], color=colors[i], linewidth=0.5, alpha=0.7)

ax.set_xlabel('Wavelength [nm]')
ax.set_ylabel('Intensity [a.u.]')
ax.set_xlim(300, 830)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(img_dir / 'ex3_polymer_all_spectra.png', dpi=300, bbox_inches='tight')
print(f"Overlay plot saved to {img_dir / 'ex3_polymer_all_spectra.png'}")
plt.close()

# Plot B: Contour plot
min_lambda = 340  # Minimum wavelength for contour plot (as in R script)
max_lambda = 860  # Maximum wavelength for contour plot

# Select wavelength range
range_mask = (wavelengths >= min_lambda) & (wavelengths <= max_lambda)
lambda_range = wavelengths[range_mask]
SM_range = SM[range_mask, :]

# Create contour plot
fig, ax = plt.subplots(figsize=(10, 8))

# Create meshgrid for contour plot
# Spectrum number as y-axis (time progression)
spectrum_numbers = np.arange(1, nspec + 1)
X, Y = np.meshgrid(lambda_range, spectrum_numbers)

# Number of contour levels
no_levels = 20

# Create filled contour plot with transposed data
contourf = ax.contourf(X, Y, SM_range.T, levels=no_levels, 
                       cmap='Blues')

# Add colorbar
cbar = plt.colorbar(contourf, ax=ax)
cbar.set_label('Intensität [a.u.]')

# Set labels and limits
ax.set_xlabel('Wavelength [nm]')
ax.set_ylabel('Spectrum No. (time)')
ax.set_xlim(min_lambda, max_lambda)
ax.set_ylim(1, nspec)

# Add minor ticks
ax.set_xticks(np.arange(340, 861, 20), minor=True)
ax.tick_params(which='minor', length=3)

plt.tight_layout()
plt.savefig(img_dir / 'ex3_polymer_contour.png', dpi=300, bbox_inches='tight')
print(f"Contour plot saved to {img_dir / 'ex3_polymer_contour.png'}")
plt.close()

print(f"\nAnalysis complete!")
print(f"Total spectra analyzed: {nspec}")
print(f"Wavelength range: {wavelengths[0]:.1f} - {wavelengths[-1]:.1f} nm")
print(f"Intensity range: {np.min(SM):.1f} - {np.max(SM):.1f} a.u.")

# ==================== THICKNESS CALCULATION ====================
print("\n" + "="*60)
print("CALCULATING FILM THICKNESS FROM INTERFERENCE PATTERNS")
print("="*60)

# Wavelength range for fitting (500-700 nm as in ex3_thermal)
fit_range = (wavelengths >= 500) & (wavelengths <= 700)
wavelengths_fit = wavelengths[fit_range]

thicknesses = []
times = []  # Spectrum number as proxy for time
fit_errors = []
reference_c = None

for i in range(nspec):
    intensities_fit = SM[fit_range, i]
    
    # Skip if all intensities are very low or negative
    if np.max(intensities_fit) < 100:
        continue
    
    # Find peaks to estimate initial c parameter
    peaks, _ = find_peaks(intensities_fit, prominence=100, distance=20)
    
    if len(peaks) < 2:
        continue
    
    # Estimate c from multiple peak pairs
    c_estimates = []
    peak_wavelengths = wavelengths_fit[peaks]
    for j in range(len(peak_wavelengths) - 1):
        lambda1 = peak_wavelengths[j]
        lambda2 = peak_wavelengths[j + 1]
        if lambda1 > lambda2:  # Ensure lambda1 < lambda2
            lambda1, lambda2 = lambda2, lambda1
        c_est = lambda1 * lambda2 / (2 * (lambda2 - lambda1))
        if c_est > 0:
            c_estimates.append(c_est)
    
    if len(c_estimates) == 0:
        continue
    
    c_guess = np.mean(c_estimates)
    
    # Use reference c from first successful fit
    if reference_c is None:
        reference_c = c_guess
    else:
        c_guess = reference_c
    
    # Initial parameter guesses
    a_guess = np.min(intensities_fit)
    b_guess = (np.max(intensities_fit) - np.min(intensities_fit)) / 2
    
    # Bounds for curve fitting
    bounds = ([0, 0, c_guess * 0.95, -2*np.pi],
              [np.max(intensities_fit), np.max(intensities_fit), c_guess * 1.05, 2*np.pi])
    
    # Try fitting with different phase initializations
    best_rmse = np.inf
    best_params = None
    
    for phase in [0, np.pi/2, np.pi, 3*np.pi/2]:
        try:
            initial_guess = [a_guess, b_guess, c_guess, phase]
            popt, pcov = curve_fit(interference_model, 
                                  wavelengths_fit, 
                                  intensities_fit,
                                  p0=initial_guess,
                                  bounds=bounds,
                                  maxfev=5000)
            
            fitted = interference_model(wavelengths_fit, *popt)
            rmse = np.sqrt(np.mean((intensities_fit - fitted)**2))
            
            if rmse < best_rmse:
                best_rmse = rmse
                best_params = popt
        except:
            continue
    
    if best_params is not None:
        a, b, c, d = best_params
        thickness = c / 2  # Physical thickness (assuming n ≈ 1)
        
        thicknesses.append(thickness)
        times.append(i + 1)  # Spectrum number (1-indexed)
        fit_errors.append(best_rmse)
        
        if (i + 1) % 100 == 0:
            rel_rmse = best_rmse / np.mean(intensities_fit) * 100
            print(f"Spectrum {i+1:4d}: d = {thickness:.3f} μm, RMSE = {best_rmse:.1f} ({rel_rmse:.1f}%)")

# Convert to arrays
thicknesses = np.array(thicknesses)
times = np.array(times)
fit_errors = np.array(fit_errors)

print(f"\nSuccessfully fitted {len(thicknesses)} out of {nspec} spectra")
print(f"Thickness range: {np.min(thicknesses):.3f} - {np.max(thicknesses):.3f} μm")
print(f"Mean thickness: {np.mean(thicknesses):.3f} ± {np.std(thicknesses):.3f} μm")

# ==================== PLOT THICKNESS VS TIME ====================
# Calculate statistics first
n_avg = min(50, len(thicknesses) // 10)
initial_thickness = np.mean(thicknesses[:n_avg])
final_thickness = np.mean(thicknesses[-n_avg:])
thickness_increase = final_thickness - initial_thickness
swelling_ratio = (final_thickness / initial_thickness - 1) * 100

fig, ax = plt.subplots(figsize=(12, 6))

# Plot thickness vs spectrum number
ax.scatter(times, thicknesses, s=10, alpha=0.6, color='blue', label='Measurements')

# Running average for trend (window size = 50)
window = 50
if len(thicknesses) >= window:
    running_avg = np.convolve(thicknesses, np.ones(window)/window, mode='valid')
    # Calculate corresponding time values for the running average
    running_times = times[:len(running_avg)]
    ax.plot(running_times, running_avg, color='red', linewidth=2, 
            label=f'Running average (n={window})')

ax.set_xlabel('Spectrum No. (time)')
ax.set_ylabel('Film thickness [μm]')
ax.grid(True, alpha=0.3)

# Add inset plot (zoom: spectra 50-250)
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
axins = inset_axes(ax, width="35%", height="35%", loc='lower right', 
                   bbox_to_anchor=(0, 0, 1, 1), bbox_transform=ax.transAxes)

# Plot data in inset
zoom_mask = (times >= 50) & (times <= 250)
axins.scatter(times[zoom_mask], thicknesses[zoom_mask], s=8, alpha=0.6, color='blue')

# Running average in inset
if len(thicknesses) >= window:
    zoom_mask_avg = (running_times >= 50) & (running_times <= 250)
    axins.plot(running_times[zoom_mask_avg], running_avg[zoom_mask_avg], 
               color='red', linewidth=1.5)

axins.set_xlim(50, 250)
axins.set_ylim(np.min(thicknesses[zoom_mask])-2, np.max(thicknesses[zoom_mask])+2)
axins.grid(True, alpha=0.3)
axins.tick_params(labelsize=8)
axins.set_xlabel('Spectrum No.', fontsize=8)
axins.set_ylabel('Thickness [μm]', fontsize=8)

# Add statistics as text box (bottom right, above inset)
stats_text = f"Initial: {initial_thickness:.1f} μm\n"
stats_text += f"Final: {final_thickness:.1f} μm\n"
stats_text += f"Swelling: {thickness_increase:.1f} μm ({swelling_ratio:.2f}%)\n"
stats_text += f"Mean: {np.mean(thicknesses):.1f} ± {np.std(thicknesses):.1f} μm\n"
stats_text += f"N = {len(thicknesses)}"

ax.text(0.98, 0.62, stats_text, transform=ax.transAxes,
        verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='white', edgecolor='black', 
        alpha=0.9, linewidth=1), fontsize=9, family='monospace')

ax.legend(loc='upper left')
plt.tight_layout()
plt.savefig(img_dir / 'ex3_polymer_thickness_vs_time.png', dpi=300, bbox_inches='tight')
print(f"\nThickness plot saved to {img_dir / 'ex3_polymer_thickness_vs_time.png'}")
plt.close()

# ==================== STATISTICS ====================
print("\n" + "="*60)
print("SWELLING STATISTICS")
print("="*60)

print(f"Initial thickness (first {n_avg} spectra): {initial_thickness:.3f} μm")
print(f"Final thickness (last {n_avg} spectra): {final_thickness:.3f} μm")
print(f"Thickness increase: {thickness_increase:.3f} μm ({swelling_ratio:.1f}%)")

