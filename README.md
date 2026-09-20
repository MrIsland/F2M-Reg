# F2M-Reg

F2M-Reg: Unsupervised RGB-D Point Cloud Registration with Frame-to-Model Optimization

Zhinan Yu, [Zheng Qin](https://scholar.google.com/citations?user=DnHBAN0AAAAJ), Yijie Tang, Yongjun Wang, [Renjiao Yi](https://renjiaoyi.github.io/), [Chenyang Zhu](https://www.zhuchenyang.net/), [Kai Xu](https://kevinkaixu.net/)

[![arXiv](https://img.shields.io/badge/arXiv-2405.00507-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2405.00507) [![Project page](https://img.shields.io/badge/Project-Page-brightgreen)](https://github.com/MrIsland/F2M_Reg) [![Dataset](https://img.shields.io/badge/HF-Dataset-yellow)](https://github.com/MrIsland/F2M_Reg)

Accepted by **IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)**.

## Introduction

This work studies the problem of unsupervised RGB-D point cloud registration, which aims at training a robust registration model without ground-truth pose supervision. Existing methods usually leverages unposed RGB-D sequences and adopt a frame-to-frame framework based on differentiable rendering to train the registration model, which enforces the photometric and geometric consistency between the two frames for supervision. However, this frame-to-frame framework is vulnerable to inconsistent factors between different frames, e.g., lighting changes, geometry occlusion, and reflective materials, which leads to suboptimal convergence of the registration model. In this paper, we propose a novel frame-to-model optimization framework named F2M-Reg for unsupervised RGB-D point cloud registration. We leverage the neural implicit field as a global model of the scene and optimize the estimated poses of the frames by registering them to the global model, and the registration model is subsequently trained with the optimized poses. Thanks to the global encoding capability of neural implicit field, our frame-to-model framework is significantly more robust to inconsistent factors between different frames and thus can provide better supervision for the registration model. Besides, we demonstrate that F2M-Reg can be further enhanced by a simplistic synthetic warming-up strategy. To this end, we construct a photorealistic synthetic dataset named Sim-RGBD to initialize the registration model for the frame-to-model optimization on real-world RGB-D sequences. Extensive experiments on four challenging benchmarks have shown that our method surpasses the previous state-of-the-art counterparts by a large margin, especially under scenarios with severe lighting changes and low overlap.
![](assets/pipeline.png)

If you find this repository useful to your research or work, it is really appreciated to star this repository✨ and cite our paper 📚.

Feel free to contact me ([zn_yu@nudt.edu.cn](mailto:zn_yu@nudt.edu.cn)) or open an issue if you have any questions or suggestions.

## 📢 News

- **2025-05-01**: The paper is available on arXiv.

This package provides training and evaluation code and environment setup. Dataset and model downloads will follow separately.

## 📋 TODO

- [ ] Publish the prepared training and evaluation code and environment setup.
- [ ] Release the dataset.
- [ ] Release the model.

## 🔧 Installation

The original `nerf-ur` environment used Python 3.8.19, PyTorch 2.0.1+cu117, torchvision 0.15.2+cu117, PyTorch3D 0.7.5, tiny-cuda-nn 1.7, and NumPy 1.21.6. The files here reconstruct the dependencies needed by this code, excluding unrelated packages from that environment.

Use Linux, an NVIDIA GPU and driver compatible with CUDA 11.7, and a C++ compiler compatible with CUDA 11.7 (for example GCC 11). Run installation on the GPU machine so that tiny-cuda-nn can select its target architecture.

```bash
git clone https://github.com/MrIsland/F2M_Reg.git
cd F2M_Reg
conda env create -f environment.yml
conda activate F2m-reg
export CUDA_HOME="$CONDA_PREFIX"
bash scripts/install.sh
```

`requirements.txt` pins runtime packages observed in the original environment. `requirements-build.txt` supplies build tools; its Cython, wheel and ninja versions are release setup choices, not a claim that those versions were installed originally. The installation downloads PyTorch and builds PyTorch3D, tiny-cuda-nn, NumpyMarchingCubes, and the local point-cloud extensions.

### C++ extensions

The point-cloud extensions follow [PointMBF](https://github.com/phdymz/PointMBF)'s [in-place build procedure](https://github.com/phdymz/PointMBF/blob/main/cpp_wrappers/compile_wrappers.sh). Their source code is included under `cpp_wrappers/`; build the shared libraries on the machine where the code will run:

```bash
bash cpp_wrappers/compile_wrappers.sh
```

This runs `python setup.py build_ext --inplace` for `grid_subsampling` and `radius_neighbors`. Python imports the resulting shared libraries from their respective package directories. Precompiled `.so` files, object files and build directories are excluded from Git. No links to another machine's compiled libraries are required.

Mesh extraction uses NumpyMarchingCubes, following the [Co-SLAM installation procedure](https://github.com/HengyiWang/Co-SLAM):

```bash
python -m pip install --no-build-isolation ./external/NumpyMarchingCubes
```

Both steps are already included in `scripts/install.sh`. PyTorch3D and tiny-cuda-nn are installed from their upstream GitHub repositories at versions `v0.7.5` and `v1.7`, respectively.

## 📊 Dataset

Download the original RGB-D sequences from the dataset authors:

| Dataset | Download and preparation |
| --- | --- |
| ScanNet | [Official download instructions](https://github.com/ScanNet/ScanNet#scannet-data) · [SensReader](https://github.com/ScanNet/ScanNet/tree/master/SensReader/python) · [Official split files](https://github.com/ScanNet/ScanNet/tree/master/Tasks/Benchmark) |
| 3DMatch | [Official dataset and RGB-D Reconstruction downloads](https://3dmatch.cs.princeton.edu/) · [RGB-D download script](http://vision.princeton.edu/projects/2016/3DMatch/downloads/rgbd-datasets/download.sh) · [Official split file](http://vision.princeton.edu/projects/2016/3DMatch/downloads/rgbd-datasets/split.txt) |

ScanNet requires requesting access under its terms of use. After downloading `.sens` files, use SensReader to extract color images, depth maps, poses and intrinsics into the layout below. For 3DMatch, obtain the RGB-D Reconstruction sequences, including camera intrinsics and poses; point-cloud fragments alone do not contain the inputs needed by this code. Extract the scene archives under a common dataset root.

[PointMBF](https://github.com/phdymz/PointMBF) refers readers to the [URR dataset guide](https://github.com/mbanani/unsupervisedRR/blob/main/docs/datasets.md), which lists the same data sources. The 3DMatch script and split links above are legacy URLs from that guide; if unavailable, use the official dataset page's RGB-D Reconstruction section. Follow the index preparation and directory layout below for F2M-Reg.

The code expects RGB-D images, intrinsics and an index pickle. Dataset files must be obtained separately. Create explicit scene lists, one scene name per line; `TRAIN, scene_name`, `VALID, scene_name` and `TEST, scene_name` lists are also supported. Use separate training, validation and test lists.

ScanNet layout:

```text
scannet/
  scene0000_00/frames/
    color/0.jpg
    depth/0.png
    pose/0.txt
    intrinsic/intrinsic_color.txt
```

3DMatch uses `scene/camera-intrinsics.txt` and `scene/seq-XX/frame-XXXXXX.color.png`, `.depth.png`, and `.pose.txt`. Sim-RGBD uses `scene/cam_params.json`, `traj_collation.txt`, and `results/frameXXXXXX.png`, `depthXXXXXX.png`.

```bash
python prepare_data.py --dataset scannet --data-root /path/to/scannet --scene-list /path/to/train-scenes.txt --split train --output data/splits/scannet_train.pkl
python prepare_data.py --dataset scannet --data-root /path/to/scannet --scene-list /path/to/valid-scenes.txt --split valid --output data/splits/scannet_valid.pkl
python prepare_data.py --dataset scannet --data-root /path/to/scannet --scene-list /path/to/test-scenes.txt --split test --output data/splits/scannet_test.pkl
```

Use `--dataset 3dmatch` or `--dataset sim_rgbd` and corresponding paths for the other datasets. `--allow-unposed` permits missing/non-finite poses only for real-data training and inserts identity placeholders; validation, testing and supervised synthetic pretraining require valid poses. Historical experiment indices can also be supplied directly.

Sim-RGBD download information will be added when the dataset is released.

## 📁 Code Structure

```text
F2M_Reg/
├── train.py                     Training entry point
├── evaluate.py                  Evaluation entry point
├── prepare_data.py              Dataset index preparation
├── config.py                    Configuration loading
├── configs/                     Five training/evaluation configurations
├── Dataset/                     ScanNet, 3DMatch and Sim-RGBD loaders
├── model/
│   ├── feature_hybrid/          RGB-D registration network
│   ├── scene_rep.py             Neural scene representation
│   ├── encodings.py
│   └── decoder.py
├── matching_real.py             Frame-to-model training
├── matching_sim.py              Synthetic pretraining
├── Mapping_pixel_dataset.py
├── BaseEngine.py
├── loss.py
├── test.py                      Evaluation implementation
├── kernels/                     KPConv kernel generation
├── utils/                       Registration, geometry and metrics
├── vision3d/                    Required geometry operators
├── cpp_wrappers/
│   ├── compile_wrappers.sh
│   ├── cpp_subsampling/         Grid subsampling C++ extension
│   ├── cpp_neighbors/           Radius-neighbor C++ extension
│   └── cpp_utils/               Shared C++ sources
├── external/NumpyMarchingCubes/ Mesh extraction extension
├── scripts/install.sh
├── tests/test_release.py
├── third_party/                 Attribution and license notices
├── environment.yml
├── requirements.txt
├── requirements-build.txt
└── README.md
```

## 🚀 Training

Synthetic pretraining:

```bash
python train.py --cfg configs/sim_rgbd_train.yaml --data-root /path/to/sim_rgbd
```

Real-data training without synthetic initialization (U):

```bash
python train.py --cfg configs/scannet_train.yaml --data-root /path/to/scannet
```

Real-data training initialized from synthetic pretraining (S):

```bash
python train.py --cfg configs/scannet_train.yaml --data-root /path/to/scannet --ckpt_path /path/to/checkpoints --ckpt_name f2m_reg_sim_pretrain.pkl
```

Use `configs/3dmatch_train.yaml` for 3DMatch. The existing checkpoint loading behavior restores the saved optimizer as well as the model. The configurations provide 20 synthetic epochs, 1 ScanNet epoch and 2 3DMatch epochs; they are public entry configurations, not a claim of newly reproduced paper results. Override index files with `--train-index` and `--valid-index` as needed.

## 🧪 Evaluation

```bash
python evaluate.py --cfg configs/scannet_test.yaml --data-root /path/to/scannet --test-index data/splits/scannet_test.pkl --ckpt_path /path/to/checkpoints --ckpt_name f2m_reg_scannet_s.pkl --view-spacing 20 --estimator refined_sc2
```

Both ScanNet and 3DMatch evaluation configurations default to `refined_sc2`, the pipeline enabled in the archived F2M-Reg evaluation code: coarse alignment, inlier filtering, SC2-PCR and iterative refinement. The command above specifies it explicitly; omitting `--estimator` uses the same configuration default. Use `configs/3dmatch_test.yaml` with the corresponding dataset and checkpoint paths for 3DMatch. Use `--view-spacing 50` for the alternate spacing setting. `--output-dir` controls the output location.

## 📦 Pretrained Models

Model downloads are not included in this initial code and environment release. Evaluation requires a compatible checkpoint. Download links will be added here when the models are released.

## ✅ Validation

```bash
python -m unittest discover -s tests -v
```

The release was checked using the mounted original environment. Both local point-cloud extensions compiled, nine regression checks passed, and six archived checkpoints loaded with strict parameter matching. The tests include synthetic RGB-D loading, C++ collation, a CPU model forward pass, small correspondence sets and checkpoint saving.

A fresh network-based environment installation, GPU training and full dataset evaluation have not yet been validated. The available validation process could not access a CUDA device. CPU checks do not establish CPU support for the complete training pipeline.

The release fixes an extra batch dimension in the low-inlier evaluation fallback, invalid checkpoint step metadata, validation pair truncation, hard-coded depth scaling, an incomplete mesh-export call, and small-set SC2-PCR indexing. In particular, retaining the final valid pair changes the historical evaluation sample count; this release should not be described as an exact reproduction of the old reported scores without re-evaluation.

## 👀 Visual Results

###  ScanNet & 3DMatch

![](assets/scannet_3DMatch.png)

###  ScanNet ++

![](assets/scannet++.png)

## 🙏 Acknowledgments

The implementation builds on [PointMBF](https://github.com/phdymz/PointMBF), [Co-SLAM](https://github.com/HengyiWang/Co-SLAM), KPConv/OverlapPredator, Vision3D, SC2-PCR and NumpyMarchingCubes. Available third-party copyright and license notices are retained in `third_party/`.

## 📚 Citation

If you find our work helpful, please consider citing:

```bibtex
@misc{yu2025f2mregunsupervisedrgbdpoint,
      title={F2M-Reg: Unsupervised RGB-D Point Cloud Registration with Frame-to-Model Optimization}, 
      author={Zhinan Yu and Zheng Qin and Yijie Tang and Yongjun Wang and Renjiao Yi and Chenyang Zhu and Kai Xu},
      year={2025},
      eprint={2405.00507},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2405.00507}, 
}
```
