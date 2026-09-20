set -eu
cd "$(dirname "$0")/.."
python -m pip install -r requirements-build.txt
python -m pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.5"
python -m pip install --no-build-isolation "git+https://github.com/NVlabs/tiny-cuda-nn.git@v1.7#subdirectory=bindings/torch"
python -m pip install --no-build-isolation ./external/NumpyMarchingCubes
bash cpp_wrappers/compile_wrappers.sh
