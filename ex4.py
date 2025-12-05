import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings

# Suppress matplotlib warnings
warnings.filterwarnings('ignore', category=UserWarning)

# Create img directory if it doesn't exist
img_dir = Path('img')
img_dir.mkdir(exist_ok=True)

# Path to data/ex4 folder
data_dir = Path('data/ex4')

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

# Read all files
files = sorted(data_dir.glob('*.txt'))
nspec = len(files)

print(f"Found {nspec} spectra files")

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

# Optional: Background correction
background_correction = False  # Set to True to enable
if background_correction:
    bg_spectrum_idx = 0  # Index of background spectrum
    bg_spectrum = SM[:, bg_spectrum_idx]
    for i in range(nspec):
        SM[:, i] = SM[:, i] - bg_spectrum

# Optional: Normalization
normalize = False  # Set to True to enable
if normalize:
    for i in range(nspec):
        SM[:, i] = SM[:, i] / np.max(SM[:, i])

# Plot A: All spectra overlaid
fig, ax = plt.subplots(figsize=(10, 6))

# Create blue color gradient with more contrast
colors = plt.cm.Blues(np.linspace(0.4, 1, nspec))

for i in range(nspec):
    ax.plot(wavelengths, SM[:, i], color=colors[i], linewidth=0.8, alpha=0.85)

ax.set_xlabel('Wavelength [nm]')
ax.set_ylabel('Intensity [a.u.]')
ax.set_xlim(300, 830)
ax.set_ylim(0, 17000)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(img_dir / 'ex4_plot_a_all_spectra.png', dpi=300, bbox_inches='tight')
plt.close()

# Plot B: Contour plot
min_lambda = 300  # Minimum wavelength for contour plot
max_lambda = 830  # Maximum wavelength for contour plot

# Select wavelength range
range_mask = (wavelengths >= min_lambda) & (wavelengths <= max_lambda)
lambda_range = wavelengths[range_mask]
SM_range = SM[range_mask, :]

# Create contour plot
fig, ax = plt.subplots(figsize=(10, 8))

# Create temperature gradient (26 to 39°C for 49 spectra)
# Temperature protocol: 26-31°C at 1°C/min, then 31-39°C at 2°C/min
temperatures = np.linspace(26, 39, nspec)

# Create meshgrid for contour plot
X, Y = np.meshgrid(temperatures, lambda_range)

# Number of contour levels
no_levels = 20

# Create filled contour plot
contourf = ax.contourf(Y, X, SM_range, levels=no_levels, 
                       cmap='Blues')  # Blue color scheme

# Add colorbar
cbar = plt.colorbar(contourf, ax=ax)
cbar.set_label('Intensity [a.u.]')

# Set labels and limits
ax.set_xlabel('Wavelength [nm]')
ax.set_ylabel('Temperature [°C]')
ax.set_xlim(min_lambda, max_lambda)
ax.set_ylim(26, 39)

# Add minor ticks
ax.set_xticks(np.arange(300, 831, 20), minor=True)
ax.tick_params(which='minor', length=3)

plt.tight_layout()
plt.savefig(img_dir / 'ex4_plot_b_contour.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"Plots saved to {img_dir}/")
