import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import find_peaks
import warnings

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

# Read all files that don't contain "ausdehnung" or "polymer" in the name
all_files = sorted(data_dir.glob('*.txt'))
files = [f for f in all_files if 'ausdehnung' not in f.name.lower() and 'polymer' not in f.name.lower()]

# Define thicknesses to plot
thicknesses = ['0.02mm', '0.03mm', '0.04mm', '0.1mm']
nominal_thicknesses_um = [20, 30, 40, 100]  # in micrometers
colors = ['#08519c', '#3182bd', '#6baed6', '#9ecae1']

# Create individual plots for each thickness
for thickness, nominal_um, color in zip(thicknesses, nominal_thicknesses_um, colors):
    # Find first file matching this thickness
    matching_files = [f for f in files if thickness in f.name]
    
    if matching_files:
        filepath = matching_files[0]
        wavelengths, intensities = read_spectrum(filepath)
        
        # Restrict to 500-700 nm range for peak detection
        mask = (wavelengths >= 500) & (wavelengths <= 700)
        wl_subset = wavelengths[mask]
        int_subset = intensities[mask]
        
        # Calculate baseline as median to identify true maxima above baseline
        baseline = np.median(int_subset)
        
        # Use different parameters for 0.1mm (more sensitive)
        if thickness == '0.1mm':
            peaks, properties = find_peaks(int_subset, prominence=50, distance=5, height=baseline)
        else:
            peaks, properties = find_peaks(int_subset, prominence=200, distance=10, height=baseline)
        
        peak_wavelengths = wl_subset[peaks]
        
        # Calculate thickness from consecutive peaks
        if len(peak_wavelengths) >= 2:
            # Calculate differences between consecutive peaks
            delta_lambda = np.diff(peak_wavelengths)
            
            # For each pair of consecutive peaks, calculate thickness
            # d = lambda1 * lambda2 / (2 * (lambda1 - lambda2))
            thicknesses_calc = []
            for i in range(len(peak_wavelengths) - 1):
                lambda1 = peak_wavelengths[i+1]  # longer wavelength
                lambda2 = peak_wavelengths[i]    # shorter wavelength
                d = (lambda1 * lambda2) / (2 * (lambda1 - lambda2))  # result in nm
                thicknesses_calc.append(d / 1000)  # convert to micrometers
            
            mean_thickness = np.mean(thicknesses_calc)
            # 95% confidence interval: mean ± 1.96 * sem
            sem = np.std(thicknesses_calc) / np.sqrt(len(thicknesses_calc))
            ci_95 = 1.96 * sem
        else:
            mean_thickness = np.nan
            ci_95 = np.nan
        
        # Plot with marked peaks
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(wavelengths, intensities, color=color, linewidth=1.5)
        
        # Mark detected peaks
        if len(peaks) > 0:
            ax.plot(wl_subset[peaks], int_subset[peaks], 'ro', markersize=4, label=f'{len(peaks)} maxima')
        
        # Add text box with thickness information
        if not np.isnan(mean_thickness):
            textstr = f'Expected: {nominal_um} μm\nCalculated: {mean_thickness:.2f} ± {ci_95:.2f} μm (95% CI)'
        else:
            textstr = f'Expected: {nominal_um} μm\nCalculated: N/A'
        
        props = dict(boxstyle='round', facecolor='white', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        ax.set_xlabel('Wavelength [nm]')
        ax.set_ylabel('Intensity [a.u.]')
        ax.set_xlim(300, 830)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f'ex3_{thickness.replace(".", "p")}.png'
        plt.savefig(img_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        pass
