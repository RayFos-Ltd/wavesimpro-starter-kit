"""
Maxwell's equations for Mie scattering.
=======================================
Compare with the analytical Mie solution on the plane through the sphere centre.

Size at ppw = 5: 2 solves, each 4.096 Mvoxel including boundaries, 0.214 GB of memory (service estimate).
"""

import numpy as np
from time import time

from wavesimpro import simulate, configure
from wsutils.create_medium import sphere_permittivity
from wsutils.mie import mie_plane
from wsutils import relative_error, plot_computed_and_reference, apodise, output_dir

NAME = "maxwell_mie"  # run name on the service and output folder
OUTPUT_DIR = output_dir(NAME)
configure(description=NAME, folder=NAME)  # every solve goes in one folder

# Parameters
wavelength = 1.0  # Wavelength in micrometer (μm)
ppw = 5  # Points per wavelength
pixel_size = wavelength / ppw  # Pixel size in micrometer (μm)
boundary_width = 4  # Boundary width in micrometer (μm)
periodic = (False, False, False)
domain_size = 24.0  # Domain size per axis in micrometer (μm)
n = 2 * round(domain_size / (2 * pixel_size))  # even, so a grid plane passes through the sphere centre
n_size = (n, n, n)  # Size of the simulation domain in pixels

# Generate a refractive index map
sphere_radius = 6.0
sphere_index = 1.2  # Refractive index of the sphere
bg_index = 1.0  # Refractive index of the background
sphere_epsilon = sphere_index**2  # Permittivity of the sphere
bg_epsilon = bg_index**2  # Permittivity of the background
permittivity, x_r, y_r, z_r = sphere_permittivity(n_size, pixel_size, sphere_radius, sphere_epsilon, bg_epsilon)
# The sphere is centred on voxel n/2 - 1 of each axis, at -pixel_size/2 from the domain centre
sphere_centre = (-pixel_size / 2,) * 3

# Create a custom source
# calculate source prefactor
k = np.sqrt(bg_epsilon) * 2 * np.pi / wavelength
prefactor = 2 * k / (1.0j * pixel_size)

# Linearly-polarized apodized plane wave
# (filter edges to reduce diffraction and the source extends into the absorbing boundaries)
source_values = np.full((1, n_size[0], n_size[1], 1),
                        prefactor * np.exp(1.0j * k * z_r[0, 0, 0]), dtype=np.complex128)
source_position = [1, 0, 0, 0]  # 1 for y-polarization
source_values, source_position = apodise((source_values, source_position),
                                         axes="xy", alpha=0.5)

# Run the wavesim iteration and get the computed field
start = time()
u_sphere, iterations, residual_norm = simulate(
    permittivity=permittivity,
    sources=[ (source_values, source_position) ], 
    wavelength=wavelength,
    pixel_size=pixel_size,
    boundary_width=boundary_width, 
    periodic=periodic
)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

# Run similar simulation, but without the medium (to get the background field)
permittivity_bg = np.full(n_size, bg_epsilon, dtype=np.complex64)

start = time()
u_bg, iterations, residual_norm = simulate(
    permittivity=permittivity_bg,
    sources=[ (source_values, source_position) ], 
    wavelength=wavelength,
    pixel_size=pixel_size,
    boundary_width=boundary_width,
    periodic=periodic
)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

# Subtract background to get the scattered field: E_y on the y-z plane through the sphere centre
i_centre = n // 2 - 1
u = (u_sphere - u_bg)[1, i_centre, ...]

# Analytical Mie scattered field, E_y on the same plane and grid
u_ref = mie_plane(n_size, pixel_size, "x", i_centre, sphere_radius, sphere_index, bg_index, wavelength,
                  center=sphere_centre, polarization="y")[1]

# Compute relative error with respect to the reference solution
re = relative_error(u, u_ref)
print(f"Relative error: {re:.2e}")

# Plot the results
plot_computed_and_reference(u, u_ref, pixel_size, re, save=True, filename=f"{OUTPUT_DIR}/{NAME}",
                            axis_labels=("y", "z"))

# Accuracy is limited by the discretization of the sphere and improves on a finer grid
# (Osnabrugge et al., 2021). The threshold applies to ppw = 5 only (error 1.09e-2 there).
threshold = 1.5e-2
assert re < threshold, f"Relative error {re} higher than {threshold}"
