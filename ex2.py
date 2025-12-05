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

# Read all Papier files
papier_files = sorted(data_dir.glob('2_Papier_*.txt'))
print(f"Found {len(papier_files)} paper spectra files")

# Create plot
fig, ax = plt.subplots(figsize=(12, 6))
color_map = {
    'blau': ('blue', 'Blue'),
    'gelb': ('gold', 'Yellow'),
    'grün': ('green', 'Green'),
    'rot': ('red', 'Red'),
    'schwarz': ('black', 'Black'),
    'türkis': ('cyan', 'Cyan'),
    'violett': ('purple', 'Purple'),
    'weiss': ('lightgray', 'White')
}

# Store spectra data
spectra_data = {}

# Read all spectra
for filepath in papier_files:
    filename = filepath.stem
    # Extract color from filename (e.g., "2_Papier_blau_FLMS..." -> "blau")
    parts = filename.split('_')
    if len(parts) >= 3:
        paper_color = parts[2]
        
        wavelengths, intensities = read_spectrum(filepath)
        
        # Store data (use first measurement if multiple)
        if paper_color not in spectra_data:
            spectra_data[paper_color] = (wavelengths, intensities)

# Calculate reflectance relative to white paper
white_wavelengths, white_intensities = spectra_data.get('weiss', (None, None))

if white_wavelengths is None:
    print("Warning: No white paper spectrum found!")
else:
    print(f"\nCalculating reflectance relative to white paper reference")
    
    # Plot 1: Absolute intensity spectra
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for paper_color, (wl, intensity) in spectra_data.items():
        plot_color, english_name = color_map.get(paper_color, ('black', paper_color.capitalize()))
        ax.plot(wl, intensity, color=plot_color, 
                linewidth=1.5, label=english_name, alpha=0.8)
    
    ax.set_xlabel('Wavelength [nm]')
    ax.set_ylabel('Intensity [a.u.]')
    ax.set_xlim(300, 800)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    
    # Create inset axes for RGB color mixing diagram
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    axins = inset_axes(ax, width="25%", height="25%", loc='upper right',
                       bbox_to_anchor=(0.05, -0.05, 1, 1), bbox_transform=ax.transAxes)
    
    # Create RGB additive color mixing diagram
    theta = np.linspace(0, 2*np.pi, 100)
    
    # Three circles for R, G, B
    # Red circle (top)
    x_r = 0.5 * np.cos(theta) + 0
    y_r = 0.5 * np.sin(theta) + 0.3
    
    # Green circle (bottom left)
    x_g = 0.5 * np.cos(theta) - 0.25
    y_g = 0.5 * np.sin(theta) - 0.15
    
    # Blue circle (bottom right)
    x_b = 0.5 * np.cos(theta) + 0.25
    y_b = 0.5 * np.sin(theta) - 0.15
    
    # Plot filled circles with transparency
    axins.fill(x_r, y_r, color='red', alpha=0.5)
    axins.fill(x_g, y_g, color='green', alpha=0.5)
    axins.fill(x_b, y_b, color='blue', alpha=0.5)
    
    axins.set_xlim(-1, 1)
    axins.set_ylim(-0.8, 1)
    axins.set_aspect('equal')
    axins.axis('off')
    
    # Add text label
    axins.text(0, -0.65, 'Additive color mixing', 
              ha='center', va='top', fontsize=8, style='italic')
    
    plt.tight_layout()
    plt.savefig(img_dir / 'ex2_paper_spectra_absolute.png', dpi=300, bbox_inches='tight')
    print(f"Absolute spectra plot saved to {img_dir / 'ex2_paper_spectra_absolute.png'}")
    plt.close()
    
    # Plot 2: Reflectance (relative to white paper)
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for paper_color, (wl, intensity) in spectra_data.items():
        if paper_color == 'weiss':
            continue  # Skip white (reflectance = 1)
        
        plot_color, english_name = color_map.get(paper_color, ('black', paper_color.capitalize()))
        
        # Calculate reflectance: R = I_color / I_white
        reflectance = intensity / white_intensities * 100  # in percent
        
        ax.plot(wl, reflectance, color=plot_color, 
                linewidth=1.5, label=english_name, alpha=0.8)
        
        print(f"{english_name}: mean reflectance = {np.mean(reflectance[wl >= 400]):.1f}%")
    
    # Add white paper as reference (100% line)
    ax.axhline(y=100, color='lightgray', linestyle='--', linewidth=2, 
               label='White (reference)', alpha=0.8)
    
    ax.set_xlabel('Wavelength [nm]')
    ax.set_ylabel('Reflectance [%]')
    ax.set_xlim(300, 800)
    ax.set_ylim(0, 120)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    plt.tight_layout()
    plt.savefig(img_dir / 'ex2_paper_reflectance.png', dpi=300, bbox_inches='tight')
    print(f"Reflectance plot saved to {img_dir / 'ex2_paper_reflectance.png'}")
    plt.close()

print("\nAnalysis complete!")
