# Data preparation

Download the raw data from the official sources and arrange it under `data/` as below.

1. **ScanNet v2**: request access at the [ScanNet project page](https://github.com/ScanNet/ScanNet)
   and download the files listed in [`data/scannet/README.md`](../data/scannet/README.md)
   into `data/scannet/scans` (and `data/scannet/scans_test`).
2. **SQA3D**: download the [SQA3D](https://github.com/SilongYong/SQA3D) task files to `data/sqa_task/`
   (`answer_dict.json` and the `balanced/` question and annotation files).
3. **Real-3DQA**: download [Real-3DQA](https://huggingface.co/datasets/Oliver-Ma/Real-3DQA) to
   `data/real3dqa/`, so that the raw split files are in `data/real3dqa/data/test/`
   (the debiased test set and the four rotation splits).

Then run, from the repository root unless stated otherwise:

```bash
# point clouds (writes data/scannet/scannet_data)
cd data/scannet && python batch_load_scannet_data.py && cd ../..

# posed RGB-D frames (writes data/scannet/posed_images[_test])
python embodiedqa/converter/generate_image_scannetv2.py --dataset_folder ./data/scannet/ --fast

# multi-view scene infos (writes data/mv_scannetv2_infos_{train,val,test}.pkl)
python embodiedqa/converter/create_scannetv2_info_pkl.py --dataset_folder ./data/scannet/ --output_dir ./data

# Real-3DQA in the SQA3D format (writes data/real3dqa/converted/sqa/)
python tools/convert_real3dqa_to_sqa.py
```

The resulting layout:

```
data
├── scannet
│   ├── meta_data
│   ├── scans, scans_test
│   ├── posed_images, posed_images_test
│   └── scannet_data
├── sqa_task
│   ├── answer_dict.json
│   └── balanced
├── real3dqa
│   ├── data/test
│   └── converted/sqa
│       ├── debiased_test_{questions,annotations}_scannetv2.json
│       └── rotation_{0,90,180,270}_{questions,annotations}_scannetv2.json
├── mv_scannetv2_infos_train.pkl
├── mv_scannetv2_infos_val.pkl
└── mv_scannetv2_infos_test.pkl
```

The question types and modality labels of the Real-3DQA test questions used in the
paper are released separately on [Hugging Face](https://huggingface.co/datasets/VictorWvv/ATOM-3DQA).
