"""CRISP on Vaihingen."""

import os
import sys

ignore_index = 255

_base_ = ["../_base_/default_runtime.py"]

repo_root = os.path.abspath(os.environ.get("CRISP_ROOT", os.getcwd()))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

custom_imports = dict(
    imports=[
        "crisp.models.crisp_segmentor",
        "crisp.transforms.crisp_transforms",
    ],
    allow_failed_imports=False,
)

model = dict(
    type="CRISPSegmentor",
    data_preprocessor=dict(
        type="SegDataPreProcessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=ignore_index,
        size=(512, 512),
    ),
    num_classes=5,
    token_length=5,
    backbone_pretrained=False,
    backbone_pretrained_path="",
    use_aux=True,
    ignore_index=ignore_index,
    loss_decode=dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=0.7),
    loss_aux=dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=0.3),
    use_multi_proto=True,
    Kmax=3,
    hyper_dim=64,
    inter_loss_weight=0.0,
    diversity_loss_weight=0.0,
    loss_all_proto_weight=0.3,
    loss_proto_mi_weight=0.05,
    proto_mi_tau=1.0,
    loss_proto_orth_weight=0.01,
    backbone_v_dt_discretize=True,
    backbone_attn_types=["mamba2", "mamba2", "mamba2", "mamba2"],
    backbone_force_dco=True,
)

data_root = os.environ.get("VAIHINGEN_ROOT", "data/vaihingen")
dataset_type = "ISPRSDataset"
clutter_label_after_reduce = 5
vaihingen_5c_metainfo = dict(
    classes=("impervious_surface", "building", "low_vegetation", "tree", "car"),
    palette=[[255, 255, 255], [0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0]],
)

load_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", reduce_zero_label=True),
    dict(type="RemapLabels", remap_dict={clutter_label_after_reduce: ignore_index}),
]

train_pipeline = [
    dict(type="RandomMosaic", prob=0.25, img_scale=(512, 512), pad_val=0, seg_pad_val=ignore_index),
    dict(type="RandomScaleFixed", keep_ratio=True, scale_list=[0.5, 0.75, 1.0, 1.25, 1.5]),
    dict(type="SmartCrop", crop_size=(512, 512), ignore_index=ignore_index, max_ratio=0.5, max_tries=10),
    dict(type="RandomRotate90", prob=0.25),
    dict(type="RandomFlip", prob=0.5, direction="horizontal"),
    dict(type="RandomFlip", prob=0.5, direction="vertical"),
    dict(type="PhotoMetricDistortion"),
    dict(type="PackSegInputs"),
]

test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(512, 512), keep_ratio=True),
    dict(type="LoadAnnotations", reduce_zero_label=True),
    dict(type="RemapLabels", remap_dict={clutter_label_after_reduce: ignore_index}),
    dict(type="PackSegInputs"),
]

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="InfiniteSampler", shuffle=True),
    dataset=dict(
        type="MultiImageMixDataset",
        dataset=dict(
            type=dataset_type,
            data_root=data_root,
            data_prefix=dict(img_path="img_dir/train", seg_map_path="ann_dir/train"),
            metainfo=vaihingen_5c_metainfo,
            pipeline=load_pipeline,
        ),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path="img_dir/val", seg_map_path="ann_dir/val"),
        metainfo=vaihingen_5c_metainfo,
        pipeline=test_pipeline,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(type="IoUMetric", iou_metrics=["mIoU", "mFscore"], beta=1)
test_evaluator = val_evaluator

_max_iters = 80000

train_cfg = dict(type="IterBasedTrainLoop", max_iters=_max_iters, val_interval=2000)
tta_model = dict(type="SegTTAModel")
tta_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(
        type="TestTimeAug",
        transforms=[
            [
                dict(type="Resize", scale_factor=0.5, keep_ratio=True),
                dict(type="Resize", scale_factor=0.75, keep_ratio=True),
                dict(type="Resize", scale_factor=1.0, keep_ratio=True),
                dict(type="Resize", scale_factor=1.25, keep_ratio=True),
                dict(type="Resize", scale_factor=1.5, keep_ratio=True),
                dict(type="Resize", scale_factor=1.75, keep_ratio=True),
            ],
            [
                dict(type="RandomFlip", prob=0.0, direction="horizontal"),
                dict(type="RandomFlip", prob=1.0, direction="horizontal"),
            ],
            [
                dict(type="LoadAnnotations", reduce_zero_label=True),
                dict(type="RemapLabels", remap_dict={clutter_label_after_reduce: ignore_index}),
            ],
            [dict(type="PackSegInputs")],
        ],
    ),
]
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

param_scheduler = [
    dict(
        type="CosineAnnealingLR",
        T_max=_max_iters,
        eta_min=1e-6,
        begin=0,
        end=_max_iters,
        by_epoch=False,
    ),
]

optimizer = dict(type="AdamW", lr=6e-5, weight_decay=0.01, betas=(0.9, 0.999))
optim_wrapper = dict(
    type="AmpOptimWrapper",
    dtype="bfloat16",
    optimizer=optimizer,
    loss_scale="dynamic",
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=10**9,
        rule="greater",
        save_best="mFscore",
        save_last=False,
        max_keep_ckpts=2,
        type="CheckpointHook",
    ),
    logger=dict(interval=50, log_metric_by_epoch=False, type="LoggerHook"),
    param_scheduler=dict(type="ParamSchedulerHook"),
    sampler_seed=dict(type="DistSamplerSeedHook"),
    timer=dict(type="IterTimerHook"),
    visualization=dict(type="SegVisualizationHook"),
)

custom_hooks = [dict(type="EMAHook", begin_iter=0)]

randomness = dict(seed=42)
env_cfg = dict(cudnn_benchmark=True, dist_cfg=dict(backend="nccl"), mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0))

work_dir = "./work_dirs/crisp_vaihingen_80k"
load_from = None
