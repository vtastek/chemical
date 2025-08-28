# --- 0. Set the Backend and Import Libraries ---
import matplotlib
matplotlib.use('TkAgg')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# --- 1A. Original "Ground Truth" Film Curve Calculation (Static) ---
log_exposure_range_orig = np.linspace(-3, 1, 400)
linear_exposure_range_orig = 10**log_exposure_range_orig
density_orig = 0.1 + 2.5 / (1 + np.exp(-3 * (log_exposure_range_orig + 1)))

MIDDLE_GRAY_INPUT = 0.18
log_exp_mg_orig = np.log10(MIDDLE_GRAY_INPUT)
# THIS IS THE SINGLE, FIXED TARGET MIDDLE GRAY OUTPUT
TARGET_MID_GRAY_OUT = np.interp(log_exp_mg_orig, log_exposure_range_orig, density_orig)

# Calculate the "Ideal Gamma" tangent for the ORIGINAL curve
gamma_at_all_points = np.gradient(density_orig, log_exposure_range_orig)
gamma_mid_tones_orig = np.interp(log_exp_mg_orig, log_exposure_range_orig, gamma_at_all_points)
c_intercept = TARGET_MID_GRAY_OUT - gamma_mid_tones_orig * log_exp_mg_orig
reference_density_orig = gamma_mid_tones_orig * log_exposure_range_orig + c_intercept

# --- 1B. Scaled Scene Linear Reference Calculation ---
scene_linear_slope = TARGET_MID_GRAY_OUT / MIDDLE_GRAY_INPUT
# Use same scene linear domain as original film curve
x_model_linear = linear_exposure_range_orig
y_scene_linear = scene_linear_slope * x_model_linear

# --- 1C. USER-PROVIDED FUNCTIONS ---
d_min_global = density_orig.min()
d_max_global = density_orig.max()

def film_gamma_density(x, d_min, middle_gray_output):
    if middle_gray_output <= d_min: return np.full_like(x, d_min)
    gamma = np.log((middle_gray_output - d_min) / (1.0 - d_min)) / np.log(MIDDLE_GRAY_INPUT)
    y = d_min + (1.0 - d_min) * np.power(x, gamma)
    return np.maximum(y, d_min)

def film_s_curve_density(x, d_min, middle_gray_output, toe_strength, shoulder_strength):
    base = film_gamma_density(x, d_min, middle_gray_output)
    if toe_strength == 0.0 and shoulder_strength == 0.0: return base
    compressed = d_min + (1.0 - d_min) * (x / (x + 0.3))  # Stronger compression to prevent >1.0
    # Smooth shoulder transition using sigmoid-like curve
    bf_sh = 1.0 / (1.0 + np.exp(-8.0 * (x - 0.6)))  # Smooth transition starting around 0.6 (153/255)
    shoulder_blend = base * (1.0 - shoulder_strength * bf_sh) + compressed * (shoulder_strength * bf_sh)
    bf_toe = np.power(1.0 - x, 2.0)
    final = shoulder_blend * (1.0 - toe_strength * bf_toe) + base * (toe_strength * bf_toe)
    current_mg = np.interp(MIDDLE_GRAY_INPUT, x, final)
    if current_mg <= d_min: return np.maximum(final, d_min)
    scale = (middle_gray_output - d_min) / (current_mg - d_min)
    corrected = d_min + (final - d_min) * scale
    return np.maximum(corrected, d_min)

def density_to_8bit(density, d_min=d_min_global, d_max=d_max_global):
    norm = (density - d_min) / max((d_max - d_min), 1e-9)
    norm = np.clip(norm, 0.0, 1.0)
    brightness = 1.0 - norm
    return np.round(np.clip(brightness, 0.0, 1.0) * 255.0).astype(np.uint8)

def apply_film_tone_curve(scene_linear, dmin, toe_strength, shoulder_strength):
    """Film projection model: Scene Linear -> Film Density -> Transmission (10^-density)"""
    
    # Step 1: Scene linear to film density (using your existing film model)  
    film_density = film_s_curve_density(scene_linear, dmin, TARGET_MID_GRAY_OUT, toe_strength, shoulder_strength)
    
    # Step 2: Film projection transmission: 10^(-density)
    transmission = np.power(10.0, -film_density)
    
    # Step 3: Always preserve middle gray, but compress highlights if needed
    mg_input_idx = np.abs(scene_linear - MIDDLE_GRAY_INPUT).argmin()
    current_mg_output = transmission[mg_input_idx]
    
    if current_mg_output > 0:
        # Always scale to get middle gray right
        scale_factor = MIDDLE_GRAY_INPUT / current_mg_output
        transmission = transmission * scale_factor
        
        # If highlights exceed 1.0, apply smooth global compression 
        max_val = np.max(transmission)
        if max_val > 1.0:
            # Apply smooth compression to entire curve to bring max down to ~0.95
            # Using: y = x / (1 + (x-1)*compression_factor) 
            compression = (max_val - 0.95) / max_val  # How much compression needed
            transmission = transmission / (1.0 + np.maximum(transmission - 0.8, 0.0) * compression)
    
    return transmission

# --- 2. Setup the Plot ---
fig, ax = plt.subplots(figsize=(9, 8))
fig.subplots_adjust(bottom=0.35, right=0.85)

# Plot static curves
blue_line, = ax.plot(linear_exposure_range_orig, density_orig, lw=3, color='blue', alpha=0.6, label='Original Film (Target)', zorder=5)
green_line, = ax.plot(linear_exposure_range_orig, reference_density_orig, color='green', linestyle='--', lw=2, label='"Ideal Gamma" of Original', zorder=4)
scene_linear_line, = ax.plot(x_model_linear, y_scene_linear, color='black', lw=2, label='Scaled Scene Linear', visible=False, zorder=4)

# Plot dynamic model curves
init_dmin, init_toe, init_shoulder = 0.1, 0.5, 0.5
# Red curve shows tone mapping result (always in brightness space)
y_tone_mapped = x_model_linear  # Start with 1:1, will be updated by sliders
gamma_line, = ax.plot(x_model_linear, x_model_linear, color='orange', lw=2, linestyle=':', label='Scene Linear (1:1)', zorder=5)
red_line, = ax.plot(x_model_linear, y_tone_mapped, color='red', lw=2.5, label='Tone Mapped Result', zorder=6)

# --- 2B. Setup the SINGLE Middle Gray Marker and Axes ---
target_mg_marker, = ax.plot(MIDDLE_GRAY_INPUT, TARGET_MID_GRAY_OUT, 'x', color='black', markersize=12, mew=3, label='Fixed Middle Gray', zorder=10)
ax.set_title('Film Curve Analysis and Modeling')
ax.set_xlabel('Exposure (linear)')
ax.set_ylabel('Film Density')
ax.grid(True, which="both", ls="--")
ax.set_xlim(-0.05, 2.0)
ax.set_ylim(-0.1, 2.6)
ax2 = ax.twinx()
ax2.set_ylabel('Digital Brightness (8-bit)')
# Invert axis for brightness: low density=255, high density=0
ax2.set_ylim(255, 0)
ax.legend(loc='upper left')

# --- 3. Create Widgets ---
ax_dmin = plt.axes([0.25, 0.20, 0.6, 0.03])
s_dmin = Slider(ax_dmin, 'Model Dmin', 0.0, 0.3, valinit=init_dmin)
ax_toe = plt.axes([0.25, 0.15, 0.6, 0.03])
s_toe = Slider(ax_toe, 'Model Toe', 0.0, 1.0, valinit=init_toe)
ax_shoulder = plt.axes([0.25, 0.10, 0.6, 0.03])
s_shoulder = Slider(ax_shoulder, 'Model Shoulder', 0.0, 1.0, valinit=init_shoulder)

# Add text display for gamma value
gamma_text = plt.figtext(0.02, 0.95, '', fontsize=10, family='monospace')

# Add middle gray marker for 0-255 scale
middle_gray_255 = MIDDLE_GRAY_INPUT * 255  # 0.18 * 255 = 45.9
mg_255_marker, = ax.plot(MIDDLE_GRAY_INPUT, middle_gray_255, 's', color='purple', markersize=8, mew=2, label=f'Middle Gray = {middle_gray_255:.1f}/255', zorder=12, visible=False)

ax_log_button = plt.axes([0.75, 0.025, 0.15, 0.04])
log_button = Button(ax_log_button, 'Switch to Log')
ax_view_button = plt.axes([0.55, 0.025, 0.15, 0.04])
view_button = Button(ax_view_button, 'Show Scene Linear')
ax_brightness_button = plt.axes([0.35, 0.025, 0.15, 0.04])
brightness_button = Button(ax_brightness_button, 'Show Brightness')
ax_develop_button = plt.axes([0.15, 0.025, 0.15, 0.04])
develop_button = Button(ax_develop_button, 'Develop')

# --- 4. Update Functions ---
is_film_model_view = True
is_brightness_view = False
is_developed = False

def update_sliders(val):
    dmin = s_dmin.val
    toe = s_toe.val
    shoulder = s_shoulder.val
    
    # Create tone mapping from scene linear -> brightness
    y_tone_mapped = apply_film_tone_curve(x_model_linear, dmin, toe, shoulder)
    
    # Scale red curve based on current view mode
    if is_brightness_view:
        # Convert to 0-255 range for brightness view
        y_tone_mapped_display = y_tone_mapped * 255.0
    else:
        # Keep as 0-1 range for density view
        y_tone_mapped_display = y_tone_mapped
    
    # Red curve shows tone mapped result
    red_line.set_ydata(y_tone_mapped_display)
    
    # Calculate and display gamma value
    if TARGET_MID_GRAY_OUT > dmin:
        gamma = np.log((TARGET_MID_GRAY_OUT - dmin) / (1.0 - dmin)) / np.log(MIDDLE_GRAY_INPUT)
        gamma_text.set_text(f'Film Gamma: {gamma:.3f}\nMiddle Gray: {MIDDLE_GRAY_INPUT} → {TARGET_MID_GRAY_OUT:.3f}\nDmin: {dmin:.3f}')
    else:
        gamma_text.set_text(f'Film Gamma: undefined\nMiddle Gray: {MIDDLE_GRAY_INPUT} → {TARGET_MID_GRAY_OUT:.3f}\nDmin: {dmin:.3f}')
    
    fig.canvas.draw_idle()

def toggle_view(event):
    global is_film_model_view
    is_film_model_view = not is_film_model_view
    green_line.set_visible(is_film_model_view)
    gamma_line.set_visible(is_film_model_view)
    red_line.set_visible(is_film_model_view)
    scene_linear_line.set_visible(not is_film_model_view)
    if is_film_model_view:
        view_button.label.set_text('Show Scene Linear')
        ax.set_title('Film Curve Analysis and Modeling')
    else:
        view_button.label.set_text('Show Film Model')
        ax.set_title('Comparison to Scaled Scene Linear')
    ax.legend(loc='upper left')
    fig.canvas.draw_idle()

def toggle_scale(event):
    current_scale = ax.get_xscale()
    if current_scale == 'linear':
        ax.set_xscale('log')
        ax.set_xlabel('Exposure (log)')
        ax2.set_visible(False)
        log_button.label.set_text('Switch to Linear')
        ax.set_xlim(0.01, 2.0)
    else:
        ax.set_xscale('linear')
        ax.set_xlabel('Exposure (linear)')
        ax2.set_visible(True)
        log_button.label.set_text('Switch to Log')
        ax.set_xlim(-0.05, 2.0)
    fig.canvas.draw_idle()

def toggle_brightness(event):
    global is_brightness_view
    is_brightness_view = not is_brightness_view
    
    if is_brightness_view:
        brightness_button.label.set_text('Show Density')
        ax.set_ylabel('Digital Brightness (0=black, 255=white)')
        ax.set_ylim(0, 255)
        ax2.set_visible(False)
        mg_255_marker.set_visible(True)
        # Update all static curves to brightness
        density_orig_brightness = density_to_8bit(density_orig)
        reference_density_orig_brightness = density_to_8bit(reference_density_orig)
        if is_developed:
            density_orig_brightness = 255 - density_orig_brightness
            reference_density_orig_brightness = 255 - reference_density_orig_brightness
        blue_line.set_ydata(density_orig_brightness)
        green_line.set_ydata(reference_density_orig_brightness)
    else:
        brightness_button.label.set_text('Show Brightness')
        ax.set_ylabel('Film Density')
        ax.set_ylim(-0.1, 2.6)
        ax2.set_visible(True)
        mg_255_marker.set_visible(False)
        # Restore original data
        if is_developed:
            d_max_orig = density_orig.max()
            blue_line.set_ydata(d_max_orig - density_orig)
            green_line.set_ydata(d_max_orig - reference_density_orig)
        else:
            blue_line.set_ydata(density_orig)
            green_line.set_ydata(reference_density_orig)
    
    # Update the dynamic curves
    update_sliders(None)

def toggle_develop(event):
    global is_developed
    is_developed = not is_developed
    
    if is_developed:
        develop_button.label.set_text('Show Negative')
        ax.set_title('Developed Positive (Final Image)')
        ax.set_ylabel('Final Image Brightness (0=black, 1=white)')
        ax.set_ylim(0, 1)
        ax2.set_visible(False)
        # Convert density to final brightness (invert and normalize)
        brightness_orig = 1.0 - (density_orig - d_min_global) / (d_max_global - d_min_global)
        brightness_ref = 1.0 - (reference_density_orig - d_min_global) / (d_max_global - d_min_global)
        blue_line.set_ydata(brightness_orig)
        green_line.set_ydata(brightness_ref)
    else:
        develop_button.label.set_text('Develop')
        ax.set_title('Film Curve Analysis and Modeling')
        ax.set_ylabel('Film Density')
        ax.set_ylim(-0.1, 2.6)
        ax2.set_visible(True)
        # Restore original density data
        blue_line.set_ydata(density_orig)
        green_line.set_ydata(reference_density_orig)
    
    # Update dynamic curves
    update_sliders(None)

# Connect functions to widgets
s_dmin.on_changed(update_sliders)
s_toe.on_changed(update_sliders)
s_shoulder.on_changed(update_sliders)
log_button.on_clicked(toggle_scale)
view_button.on_clicked(toggle_view)
brightness_button.on_clicked(toggle_brightness)
develop_button.on_clicked(toggle_develop)

# Initialize the display
update_sliders(None)

plt.show()