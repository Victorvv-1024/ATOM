# Installation

Tested with Ubuntu, CUDA 11.8, Python 3.10, PyTorch 2.2.0, mmcv 2.1.0, mmdet 3.3.0,
mmengine 0.10.7, PyTorch3D 0.7.8 and transformers 4.51.3.

```bash
conda create -n atom python=3.10 -y
conda activate atom
conda install pytorch==2.2.0 torchvision==0.17.0 pytorch-cuda=11.8 -c pytorch -c nvidia -y

# mmcv with CUDA ops, built for this PyTorch / CUDA pair
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.2/index.html

# PyTorch3D (see https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md)
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"

pip install -r requirements.txt
pip install -e .
```

The Swin-B image encoder (`microsoft/swin-base-patch4-window7-224-in22k`) and the
SBERT text encoder (`sentence-transformers/all-mpnet-base-v2`) are downloaded from
the Hugging Face Hub on first use.
