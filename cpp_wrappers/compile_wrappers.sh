set -eu
cd "$(dirname "$0")"
(cd cpp_subsampling && python setup.py build_ext --inplace)
(cd cpp_neighbors && python setup.py build_ext --inplace)
