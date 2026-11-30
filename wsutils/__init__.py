from . import create_medium
from . import create_source
from . import plotting
from . import power
from . import propagation
from . import gds
from . import mie
from . import utilities
from .create_medium import (
    random_permittivity,
    sphere_permittivity,
    cuboids_permittivity
)
from .create_source import (
    point_source,
    plane_wave,
    gaussian_beam,
    source_angled,
    expand_source_shape,
    check_source_parameters,
    polarization_,
    apodise,
    make_directional
)
from .plotting import plot_computed, plot_computed_and_reference, OUTPUT_DIR, output_dir
from .power import power_flux, absorbed_power
from .gds import write_gds, circle
from .propagation import propagate
from .mie import mie_coefficients, mie_field, mie_plane
from .utilities import (
    normalize,
    laplace_kernel_1d,
    diff_kernel_1d,
    _ulp,
    plot_difference,
    all_close,
    max_abs_error,
    max_relative_error,
    relative_error,
    plot_fields,
    relative_error_check,
    analytical_solution
)
