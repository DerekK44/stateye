"""
Builds the Cython extensions.  Everything else about the package is declared in
pyproject.toml.
"""
import os

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

cython_files = [
    ("xiaolin_wu", ("stateye", "xiaolin_wu.pyx")),
    ("ideal_cdr", ("stateye", "ideal_cdr.pyx")),
    ("measurements.utilities", ("stateye", "measurements", "utilities.pyx")),
]
extensions = []
for name, source in cython_files:
    extensions.append(
        Extension(
            f"stateye.{name}",
            [os.path.join(*source)],
            include_dirs=[numpy.get_include()],
            language="c++",
            extra_compile_args=["-ffast-math"],
            define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
        )
    )

# Always regenerate the C++ sources: ones left over from a build against a
# different NumPy version do not compile.
setup(ext_modules=cythonize(extensions, force=True))
