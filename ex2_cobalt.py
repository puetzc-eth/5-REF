import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Create img directory if it doesn't exist
img_dir = Path('img')
img_dir.mkdir(exist_ok=True)

# Path to data/ex2 folder
data_dir = Path('data/ex2')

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

# Read all Cobalt files
cobalt_files = sorted(data_dir.glob('2_Cobalt_*.txt'))
nspec = len(cobalt_files)

print(f"Found {nspec} Cobalt spectra files")

# Read first file to get wavelength array
wavelengths, _ = read_spectrum(cobalt_files[0])
n_points = len(wavelengths)

# Create spectrum matrix
SM = np.zeros((n_points, nspec))

# Read all spectra
for i, filepath in enumerate(cobalt_files):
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
    print(f"Background corrected using spectrum {bg_spectrum_idx + 1}")

# Optional: Normalization
normalize = False  # Set to True to enable
if normalize:
    for i in range(nspec):
        SM[:, i] = SM[:, i] / np.max(SM[:, i])
    print("Spectra normalized")

# ==================== Plot A: All spectra overlaid ====================
fig, ax = plt.subplots(figsize=(12, 7))

# Create blue color gradient
colors = plt.cm.Blues(np.linspace(0.3, 1, nspec))

for i in range(nspec):
    ax.plot(wavelengths, SM[:, i], color=colors[i], linewidth=0.5, alpha=0.7)

ax.set_xlabel('Wavelength [nm]')
ax.set_ylabel('Intensity [a.u.]')
ax.set_xlim(300, 830)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(img_dir / 'ex2_cobalt_overlay.png', dpi=300, bbox_inches='tight')
print(f"Overlay plot saved to {img_dir / 'ex2_cobalt_overlay.png'}")
plt.close()

# ==================== Plot B: Contour plot ====================
# Wavelength range for contour plot
min_lambda = 300  # Minimum wavelength
max_lambda = 830  # Maximum wavelength

# Select wavelength range
range_mask = (wavelengths >= min_lambda) & (wavelengths <= max_lambda)
lambda_range = wavelengths[range_mask]
SM_range = SM[range_mask, :]

# Create contour plot
fig, ax = plt.subplots(figsize=(12, 8))

# Create meshgrid for contour plot
spectrum_numbers = np.arange(1, nspec + 1)
X, Y = np.meshgrid(lambda_range, spectrum_numbers)

# Number of contour levels
no_levels = 20

# Create filled contour plot with blue color scheme
contourf = ax.contourf(X, Y, SM_range.T, levels=no_levels, 
                       cmap='Blues')

# Add colorbar
cbar = plt.colorbar(contourf, ax=ax)
cbar.set_label('Intensity [a.u.]')

# Set labels and limits
ax.set_xlabel('Wavelength [nm]')
ax.set_ylabel('Spectrum No.')
ax.set_xlim(min_lambda, max_lambda)
ax.set_ylim(1, nspec)

# Add minor ticks (every 20 nm)
ax.set_xticks(np.arange(200, 901, 20), minor=True)
ax.tick_params(which='minor', length=3)

plt.tight_layout()
plt.savefig(img_dir / 'ex2_cobalt_contour.png', dpi=300, bbox_inches='tight')
print(f"Contour plot saved to {img_dir / 'ex2_cobalt_contour.png'}")
plt.close()

print(f"\nAnalysis complete!")
print(f"Total spectra analyzed: {nspec}")
print(f"Wavelength range: {wavelengths[0]:.1f} - {wavelengths[-1]:.1f} nm")
print(f"Intensity range: {np.min(SM):.1f} - {np.max(SM):.1f} a.u.")
