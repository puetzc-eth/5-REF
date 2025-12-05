import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from scipy.signal import find_peaks
import warnings

# Suppress matplotlib warnings
warnings.filterwarnings('ignore', category=UserWarning)

# Create img directory if it doesn't exist
img_dir = Path('img')
img_dir.mkdir(exist_ok=True)

# Path to data/ex1 folder
data_dir = Path('data/ex1')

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
    
    return wavelengths, intensities

# Find all .txt files in the folder
txt_files = sorted(data_dir.glob('*.txt'))

# Separate phone spectra from others
phone_files = [f for f in txt_files if 'Phone' in f.name]
other_files = [f for f in txt_files if 'Phone' not in f.name]

# Color mapping for phone spectra
color_map = {
    'blau': ('blue', 'Blue'),
    'grün': ('green', 'Green'),
    'pink': ('magenta', 'Pink'),
    'rot': ('red', 'Red'),
    'white': ('black', 'White')
}

# Plot 1: All iPhone spectra in one plot
fig, ax = plt.subplots(figsize=(10, 6))

# Track which colors have been plotted
plotted_colors = set()

for filepath in phone_files:
    wavelengths, intensities = read_spectrum(filepath)
    wavelengths = np.array(wavelengths)
    intensities = np.array(intensities)
    
    # Extract color from filename
    color_label = None
    line_color = None
    label_name = None
    for key, (color, label) in color_map.items():
        if key in filepath.name:
            color_label = key
            line_color = color
            label_name = label
            break
    
    # Only plot if this color hasn't been plotted yet
    if color_label and color_label not in plotted_colors:
        ax.plot(wavelengths, intensities, color=line_color, linewidth=1.5, label=f'Phone {label_name}')
        
        # Skip annotations for pink and white
        if color_label not in ['pink', 'white']:
            # Find maximum in the visible range (200-800 nm)
            mask = (wavelengths >= 200) & (wavelengths <= 800)
            if np.any(mask):
                visible_wavelengths = wavelengths[mask]
                visible_intensities = intensities[mask]
                max_idx = np.argmax(visible_intensities)
                max_wavelength = visible_wavelengths[max_idx]
                max_intensity = visible_intensities[max_idx]
                
                # Store max intensity for y-limit calculation
                if 'max_y' not in locals():
                    max_y = max_intensity
                else:
                    max_y = max(max_y, max_intensity)
        
        plotted_colors.add(color_label)

# Set y-limit with extra space for annotations
ax.set_ylim(bottom=ax.get_ylim()[0], top=max_y * 1.25 if 'max_y' in locals() else ax.get_ylim()[1])

# Now add annotations after y-limits are set
plotted_colors = set()
for filepath in phone_files:
    wavelengths, intensities = read_spectrum(filepath)
    wavelengths = np.array(wavelengths)
    intensities = np.array(intensities)
    
    # Extract color from filename
    color_label = None
    line_color = None
    label_name = None
    for key, (color, label) in color_map.items():
        if key in filepath.name:
            color_label = key
            line_color = color
            label_name = label
            break
    
    # Only annotate if this color hasn't been annotated yet and not pink/white
    if color_label and color_label not in plotted_colors and color_label not in ['pink', 'white']:
        # Find maximum in the visible range (200-800 nm)
        mask = (wavelengths >= 200) & (wavelengths <= 800)
        if np.any(mask):
            visible_wavelengths = wavelengths[mask]
            visible_intensities = intensities[mask]
            max_idx = np.argmax(visible_intensities)
            max_wavelength = visible_wavelengths[max_idx]
            max_intensity = visible_intensities[max_idx]
            
            # Add arrow pointing to maximum
            ax.annotate(f'{max_wavelength:.1f} nm', 
                       xy=(max_wavelength, max_intensity), 
                       xytext=(max_wavelength, max_intensity + max_intensity * 0.15),
                       arrowprops=dict(arrowstyle='->', color=line_color, lw=1.5),
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, 
                                edgecolor=line_color, linewidth=2),
                       fontsize=9, ha='center', color='black', weight='bold')
        
        plotted_colors.add(color_label)

ax.set_xlabel('Wavelength [nm]')
ax.set_ylabel('Intensity [a.u.]')
ax.set_xlim(200, 800)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(img_dir / 'ex1_phone_spectra.png', dpi=300, bbox_inches='tight')
plt.close()

# Plot 2: Sunlight spectra
sunlight_files = [f for f in other_files if 'sunlight' in f.name.lower()]

fig, ax = plt.subplots(figsize=(10, 6))

# Define blue color shades
blue_colors = ['#08519c', '#3182bd', '#6baed6', '#9ecae1', '#c6dbef']

# Store data for Fraunhofer line detection
all_wavelengths = []
all_intensities = []

for idx, filepath in enumerate(sunlight_files):
    # Skip first two files (indices 0 and 1 correspond to blue and orange in default color cycle)
    if idx in [0, 1]:
        continue
        
    wavelengths, intensities = read_spectrum(filepath)
    wavelengths = np.array(wavelengths)
    intensities = np.array(intensities)
    
    # Store for peak detection (use first valid spectrum)
    if len(all_wavelengths) == 0:
        all_wavelengths = wavelengths
        all_intensities = intensities
    
    # Extract label from filename
    if 'window_open' in filepath.name:
        label = 'Sunlight with window'
    else:
        label = 'Sunlight without window'
    
    # Use blue color shades (adjust index since we skip first two)
    color_idx = (idx - 2) % len(blue_colors)
    ax.plot(wavelengths, intensities, linewidth=1.2, label=label, color=blue_colors[color_idx])

# Find Fraunhofer lines (absorption lines = local minima in the spectrum)
if len(all_intensities) > 0:
    # Filter to visible range
    mask = (all_wavelengths >= 200) & (all_wavelengths <= 800)
    visible_wl = all_wavelengths[mask]
    visible_int = all_intensities[mask]
    
    # Find local minima (Fraunhofer lines)
    # Use negative intensities to find minima as peaks
    peaks, properties = find_peaks(-visible_int, prominence=np.std(visible_int)*0.15, distance=8)
    
    # Sort by prominence and keep top 15 most significant to capture O2 lines
    if len(peaks) > 0:
        prominences = properties['prominences']
        top_indices = np.argsort(prominences)[-15:]  # Get top 15 most prominent
        top_peaks = peaks[top_indices]
        
        detected_wavelengths = []
        
        # Known Fraunhofer lines with element assignments
        known_fraunhofer = {
            393.4: ('Ca K', 'Ca'),
            396.8: ('Ca H', 'Ca'),
            410.2: ('H δ', 'H'),
            434.0: ('H γ', 'H'),
            486.1: ('H β', 'H'),
            517.3: ('Mg b', 'Mg'),
            589.0: ('Na D2', 'Na'),
            589.6: ('Na D1', 'Na'),
            627.0: ('O2', 'O₂'),
            656.3: ('H α', 'H'),
            686.0: ('O2 B', 'O₂'),
            760.0: ('O2 A', 'O₂')
        }
        
        # Manually add O2 lines to be marked
        manual_o2_lines = [627.0, 686.0, 760.0]
        
        # Mark Fraunhofer lines from automatic detection
        for peak_idx in sorted(top_peaks):
            wl = visible_wl[peak_idx]
            intensity = visible_int[peak_idx]
            detected_wavelengths.append(wl)
            
            # Skip specific wavelengths
            if 392 < wl < 393 or 531 < wl < 533:
                continue
            
            # Find closest known Fraunhofer line
            closest_wl = min(known_fraunhofer.keys(), key=lambda x: abs(x - wl))
            if abs(closest_wl - wl) < 5:  # Within 5 nm
                line_name, element = known_fraunhofer[closest_wl]
                label_text = f'{wl:.1f} ({element})'
            else:
                label_text = f'{wl:.1f}'
            
            ax.axvline(x=wl, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
            # Place labels at the bottom instead of top
            ax.text(wl, ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0])*-0.105, label_text, 
                   rotation=90, va='bottom', ha='right', fontsize=7, color='red', weight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='red', linewidth=1.5))
        
        # Mark manual O2 lines regardless of automatic detection
        for o2_wl in manual_o2_lines:
            # Check if not already marked by automatic detection
            if not any(abs(d - o2_wl) < 5 for d in detected_wavelengths):
                ax.axvline(x=o2_wl, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
                # Place labels at the bottom
                ax.text(o2_wl, ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0])*-0.105, f'{o2_wl:.1f} (O₂)', 
                       rotation=90, va='bottom', ha='right', fontsize=7, color='red', weight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='red', linewidth=1.5))
        
    else:
        pass

# Add inset plot for zoom region 300-400 nm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Create inset axes
axins = inset_axes(ax, width="30%", height="30%", loc='upper left', borderpad=2)

# Plot the same data in the inset with zoom
for idx, filepath in enumerate(sunlight_files):
    if idx in [0, 1]:
        continue
    wavelengths, intensities = read_spectrum(filepath)
    wavelengths = np.array(wavelengths)
    intensities = np.array(intensities)
    color_idx = (idx - 2) % len(blue_colors)
    axins.plot(wavelengths, intensities, linewidth=1.2, color=blue_colors[color_idx])

# Set zoom region
axins.set_xlim(300, 400)
zoom_mask = (visible_wl >= 300) & (visible_wl <= 400)
if np.any(zoom_mask):
    zoom_int = visible_int[zoom_mask]
    axins.set_ylim(np.min(zoom_int)*0.95, np.max(zoom_int)*1.05)

# Mark Fraunhofer lines in the inset
for peak_idx in sorted(top_peaks):
    wl = visible_wl[peak_idx]
    if 300 <= wl <= 400:
        axins.axvline(x=wl, color='red', linestyle='--', linewidth=1, alpha=0.7)

# Remove axis labels but keep tick labels
axins.set_xlabel('')
axins.set_ylabel('')
axins.tick_params(labelsize=7, labelleft=False)  # Remove y-axis tick labels
axins.grid(True, alpha=0.3)

ax.set_xlabel('Wavelength [nm]')
ax.set_ylabel('Intensity [a.u.]')
ax.set_xlim(200, 800)
ax.set_ylim(bottom=-10000)  # Start y-axis at -10000 to prevent label overlap
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(img_dir / 'ex1_sunlight_spectra.png', dpi=300, bbox_inches='tight')
plt.close()

# Plot 3: Hg-Ar lamp spectrum
hg_ar_files = [f for f in other_files if 'Hg_Ar' in f.name]

if hg_ar_files:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for filepath in hg_ar_files:
        wavelengths, intensities = read_spectrum(filepath)
        wavelengths = np.array(wavelengths)
        intensities = np.array(intensities)
        
        ax.plot(wavelengths, intensities, linewidth=1.2, color='#08519c')
    
    # Known Hg and Ar emission lines (nm) - from manufacturer reference
    hg_lines = {
        253.65: 'Hg', 296.73: 'Hg', 302.15: 'Hg', 313.16: 'Hg', 334.15: 'Hg',
        365.01: 'Hg', 404.66: 'Hg', 407.78: 'Hg', 435.84: 'Hg', 546.08: 'Hg', 
        576.96: 'Hg', 579.07: 'Hg'
    }
    
    ar_lines = {
        696.54: 'Ar', 706.72: 'Ar', 714.7: 'Ar', 727.29: 'Ar',
        738.4: 'Ar', 750.39: 'Ar', 763.51: 'Ar', 772.38: 'Ar',
        794.82: 'Ar', 800.62: 'Ar', 811.53: 'Ar', 826.45: 'Ar',
        842.46: 'Ar', 852.14: 'Ar', 912.3: 'Ar', 922.45: 'Ar'
    }
    
    all_lines = {**hg_lines, **ar_lines}
    
    # Find peaks in the spectrum for annotation
    mask = (wavelengths >= 200) & (wavelengths <= 800)
    visible_wl = wavelengths[mask]
    visible_int = intensities[mask]
    
    # Mark all manufacturer reference lines
    for ref_wl, element in all_lines.items():
        if 200 <= ref_wl <= 800:
            ax.axvline(x=ref_wl, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
            label_text = f'{ref_wl:.2f} ({element})'
            # Place labels at consistent height - lower for peaks >500nm
            label_height = 15000 if ref_wl > 500 else 42000
            ax.text(ref_wl, label_height, label_text, 
                   rotation=90, va='bottom', ha='right', fontsize=7, color='red', weight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='red', linewidth=1.5))
    
    # Add inset plot for zoom region 690-800 nm
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    
    # Create inset axes
    axins = inset_axes(ax, width="35%", height="35%", loc='upper right', borderpad=2)
    
    # Plot the spectrum in the inset with zoom
    axins.plot(wavelengths, intensities, linewidth=1.2, color='#08519c')
    
    # Set zoom region
    axins.set_xlim(690, 800)
    zoom_mask = (wavelengths >= 690) & (wavelengths <= 800)
    if np.any(zoom_mask):
        zoom_int = intensities[zoom_mask]
        axins.set_ylim(0, np.max(zoom_int)*1.1)
    
    # Mark reference lines in the inset
    for ref_wl, element in all_lines.items():
        if 690 <= ref_wl <= 800:
            axins.axvline(x=ref_wl, color='red', linestyle='--', linewidth=1, alpha=0.7)
    
    # Format inset
    axins.set_xlabel('')
    axins.set_ylabel('')
    axins.tick_params(labelsize=7, labelleft=False)
    axins.grid(True, alpha=0.3)
    
    ax.set_xlabel('Wavelength [nm]')
    ax.set_ylabel('Intensity [a.u.]')
    ax.set_xlim(200, 800)
    ax.set_ylim(0, 50000)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(img_dir / 'ex1_hg_ar_spectrum.png', dpi=300, bbox_inches='tight')
    plt.close()

# Plot 4: PLED spectra
pled_files = [f for f in other_files if 'PLED' in f.name]

if pled_files:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Define blue color shades
    blue_colors = ['#08519c', '#3182bd', '#6baed6', '#9ecae1', '#c6dbef']
    
    for idx, filepath in enumerate(pled_files):
        wavelengths, intensities = read_spectrum(filepath)
        wavelengths = np.array(wavelengths)
        intensities = np.array(intensities)
        
        label = filepath.stem.replace('_FLMS005871', '').replace('_00001', '').replace('_00002', '')
        color_idx = idx % len(blue_colors)
        ax.plot(wavelengths, intensities, linewidth=1.2, label=label, color=blue_colors[color_idx])
    
    ax.set_xlabel('Wavelength [nm]')
    ax.set_ylabel('Intensity [a.u.]')
    ax.set_xlim(200, 800)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(img_dir / 'ex1_pled_spectra.png', dpi=300, bbox_inches='tight')
    plt.close()

# Plot 5: All other spectra in individual subplots
remaining_files = [f for f in other_files if 'sunlight' not in f.name.lower() and 'Hg_Ar' not in f.name and 'PLED' not in f.name]
n_files = len(remaining_files)

if n_files > 0:
    n_cols = 3
    n_rows = (n_files + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten() if n_files > 1 else [axes]

    for idx, filepath in enumerate(remaining_files):
        wavelengths, intensities = read_spectrum(filepath)
        filename = filepath.stem
        
        # Plot
        axes[idx].plot(wavelengths, intensities, linewidth=0.8)
        axes[idx].set_xlabel('Wavelength [nm]')
        axes[idx].set_ylabel('Intensity [a.u.]')
        axes[idx].set_xlim(200, 800)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].text(0.02, 0.98, filename, transform=axes[idx].transAxes, 
                       fontsize=8, verticalalignment='top', bbox=dict(boxstyle='round', 
                       facecolor='wheat', alpha=0.5))

    # Hide empty subplots
    for idx in range(n_files, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(img_dir / 'ex1_other_spectra.png', dpi=300, bbox_inches='tight')
    plt.close()
