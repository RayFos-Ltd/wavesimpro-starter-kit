"""Analytical Mie solution: a plane wave scattered by a homogeneous sphere.

Series solution of Bohren and Huffman, "Absorption and Scattering of Light by Small
Particles" (Wiley, 1983), chapter 4, with time dependence exp(-i omega t). The incident wave
travels along +z with unit amplitude and zero phase at the sphere centre. The field is
evaluated only at the points asked for, so a single plane costs a single plane.
"""

import numpy as np
from scipy.special import spherical_jn, spherical_yn

_AXES = {"x": 0, "y": 1, "z": 2}


def mie_coefficients(size_parameter, m, n_terms=None):
    """Scattering (a_n, b_n) and internal (c_n, d_n) coefficients for n = 1 .. n_terms.

    size_parameter: k a, with k the wavenumber in the background medium.
    m: refractive index of the sphere relative to the background (may be complex).
    n_terms: defaults to ceil(x + 4 x^(1/3) + 2) (Wiscombe).
    """
    x = size_parameter
    if n_terms is None:
        n_terms = int(np.ceil(x + 4 * x ** (1 / 3) + 2))
    n = np.arange(1, n_terms + 1)
    mx = m * x

    # Riccati-Bessel functions psi(z) = z j_n(z), xi(z) = z h_n(z), and their derivatives
    jx, djx = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    hx = jx + 1j * spherical_yn(n, x)
    dhx = djx + 1j * spherical_yn(n, x, derivative=True)
    jmx, djmx = spherical_jn(n, mx), spherical_jn(n, mx, derivative=True)
    psi_x, dpsi_x = x * jx, jx + x * djx
    xi_x, dxi_x = x * hx, hx + x * dhx
    psi_mx, dpsi_mx = mx * jmx, jmx + mx * djmx

    a = (m * psi_mx * dpsi_x - psi_x * dpsi_mx) / (m * psi_mx * dxi_x - xi_x * dpsi_mx)
    b = (psi_mx * dpsi_x - m * psi_x * dpsi_mx) / (psi_mx * dxi_x - m * xi_x * dpsi_mx)
    c = (m * psi_x * dxi_x - m * xi_x * dpsi_x) / (psi_mx * dxi_x - m * xi_x * dpsi_mx)
    d = (m * psi_x * dxi_x - m * xi_x * dpsi_x) / (m * psi_mx * dxi_x - xi_x * dpsi_mx)
    return a, b, c, d


def mie_field(x, y, z, radius, n_sphere, n_background, wavelength, center=(0.0, 0.0, 0.0),
              polarization="y", total=False, n_terms=None):
    """Electric field of the Mie solution at the points (x, y, z), lengths in micrometer (μm).

    The incident wave travels along +z; polarization is "x", "y" or an angle in radians from
    the x axis. With total=False the scattered field is returned: outside the sphere the
    field minus the incident wave, inside it the internal field minus the incident wave
    (what a solve with the sphere minus a solve without it gives). A point exactly on the
    surface counts as inside.

    Returns an array of shape (3, *shape) holding (E_x, E_y, E_z), where shape is the
    broadcast shape of x, y and z.
    """
    alpha = {"x": 0.0, "y": np.pi / 2}.get(polarization, polarization)
    x, y, z = np.broadcast_arrays(*(np.asarray(v, dtype=float) - c for v, c in zip((x, y, z), center)))
    shape = x.shape

    # Frame in which the polarization is along x
    ca, sa = np.cos(alpha), np.sin(alpha)
    xp = (x * ca + y * sa).ravel()
    yp = (-x * sa + y * ca).ravel()
    zp = z.ravel().copy()

    r = np.sqrt(xp**2 + yp**2 + zp**2)
    at_centre = r == 0
    zp[at_centre] = 1e-9 * wavelength  # the series is singular at r = 0; the field is smooth there
    r[at_centre] = zp[at_centre]
    cos_t = zp / r
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
    phi = np.arctan2(yp, xp)
    cos_p, sin_p = np.cos(phi), np.sin(phi)

    k = 2 * np.pi * n_background / wavelength
    k1 = 2 * np.pi * n_sphere / wavelength
    a, b, c, d = mie_coefficients(k * radius, n_sphere / n_background, n_terms)

    outside = r > radius
    inside = ~outside
    rho = np.where(outside, k * r, k1 * r).astype(complex)

    e_r = np.zeros(r.shape, complex)
    e_t = np.zeros(r.shape, complex)
    e_p = np.zeros(r.shape, complex)
    pi_prev, pi_n = np.zeros_like(cos_t), np.ones_like(cos_t)  # pi_0, pi_1
    for n in range(1, len(a) + 1):
        if n > 1:
            pi_prev, pi_n = pi_n, ((2 * n - 1) * cos_t * pi_n - n * pi_prev) / (n - 1)
        tau_n = n * cos_t * pi_n - (n + 1) * pi_prev

        # Radial function: h_n outside, j_n inside; dz = [rho z_n(rho)]'
        zn = np.empty(r.shape, complex)
        dzn = np.empty(r.shape, complex)
        ro, ri = rho[outside].real, rho[inside]
        jo, yo = spherical_jn(n, ro), spherical_yn(n, ro)
        zn[outside] = jo + 1j * yo
        dzn[outside] = zn[outside] + ro * (spherical_jn(n, ro, True) + 1j * spherical_yn(n, ro, True))
        zn[inside] = spherical_jn(n, ri)
        dzn[inside] = zn[inside] + ri * spherical_jn(n, ri, True)

        # Coefficients of N_e1n and M_o1n: scattered field outside, internal field inside
        e_n = 1j**n * (2 * n + 1) / (n * (n + 1))
        coef_n = e_n * np.where(outside, 1j * a[n - 1], -1j * d[n - 1])
        coef_m = e_n * np.where(outside, -b[n - 1], c[n - 1])

        e_r += coef_n * cos_p * n * (n + 1) * sin_t * pi_n * zn / rho
        e_t += coef_n * cos_p * tau_n * dzn / rho + coef_m * cos_p * pi_n * zn
        e_p += -coef_n * sin_p * pi_n * dzn / rho - coef_m * sin_p * tau_n * zn

    ex = e_r * sin_t * cos_p + e_t * cos_t * cos_p - e_p * sin_p
    ey = e_r * sin_t * sin_p + e_t * cos_t * sin_p + e_p * cos_p
    ez = e_r * cos_t - e_t * sin_t

    incident = np.exp(1j * k * z.ravel())
    if total:
        ex[outside] += incident[outside]
    else:
        ex[inside] -= incident[inside]

    field = np.stack([ex * ca - ey * sa, ex * sa + ey * ca, ez])  # back to the original frame
    return field.reshape((3, *shape))


def mie_plane(n_size, pixel_size, axis, index, radius, n_sphere, n_background, wavelength,
              center=(0.0, 0.0, 0.0), polarization="y", total=False, n_terms=None):
    """Mie field on one grid plane of a simulation domain.

    Voxel i on an axis of n voxels sits at (i + 0.5 - n/2) * pixel_size, so the origin is the
    domain centre. axis ("x", "y", "z" or 0, 1, 2) is the axis held fixed at voxel index.
    Returns (3, n_a, n_b): (E_x, E_y, E_z) over the two remaining axes, in x, y, z order.
    """
    axis = _AXES.get(axis, axis)
    coords = [(np.arange(n) + 0.5 - n / 2) * pixel_size for n in n_size]
    coords[axis] = coords[axis][index:index + 1]
    grid = np.meshgrid(*coords, indexing="ij")
    field = mie_field(*grid, radius, n_sphere, n_background, wavelength, center, polarization, total, n_terms)
    return np.squeeze(field, axis=1 + axis)
