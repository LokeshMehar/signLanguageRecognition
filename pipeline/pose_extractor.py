#!/usr/bin/env python3
"""
Extract pose landmarks from video frames using MediaPipe Holistic.
Runs in parallel across CPU cores with some speed optimizations:
  - frame skipping (temporal stride)
  - reduced model complexity
  - resize before processing
  
Outputs one .npy per video sample with shape (T, 225).
"""

import os
import glob
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor


# -- extraction settings --
FRAME_SKIP = 2            # take every 2nd frame
RESIZE_TO = 224           # resize input frames
MP_COMPLEXITY = 0         # fastest mediapipe model
WORKERS = 4               # parallel workers


def create_holistic():
    """spin up a fresh mediapipe holistic instance"""
    import mediapipe as mp
    return mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=MP_COMPLEXITY,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def get_landmarks(image_rgb, holistic):
    """
    Pull out pose + hand landmarks from a single frame.
    Returns 225-dim vector:
      pose  = 33 joints * 3 coords
      lhand = 21 joints * 3 coords
      rhand = 21 joints * 3 coords
    """
    result = holistic.process(image_rgb)
    vec = []

    # pose landmarks
    if result.pose_landmarks:
        for pt in result.pose_landmarks.landmark:
            vec.extend([pt.x, pt.y, pt.z])
    else:
        vec.extend([0.0] * 99)  # 33*3

    # left hand
    if result.left_hand_landmarks:
        for pt in result.left_hand_landmarks.landmark:
            vec.extend([pt.x, pt.y, pt.z])
    else:
        vec.extend([0.0] * 63)  # 21*3

    # right hand
    if result.right_hand_landmarks:
        for pt in result.right_hand_landmarks.landmark:
            vec.extend([pt.x, pt.y, pt.z])
    else:
        vec.extend([0.0] * 63)  # 21*3

    return np.array(vec, dtype=np.float32)


def process_sample(args):
    """process all frames for a single video sample"""
    sample_dir, output_dir = args
    sample_name = os.path.basename(sample_dir)
    save_path = os.path.join(output_dir, f"{sample_name}.npy")

    # skip if already done
    if os.path.exists(save_path):
        return

    holistic = create_holistic()

    # grab all frame images and apply stride
    frame_paths = sorted(
        glob.glob(os.path.join(sample_dir, "*.png"))
        + glob.glob(os.path.join(sample_dir, "*.jpg"))
    )[::FRAME_SKIP]

    all_features = []
    for fpath in frame_paths:
        img = cv2.imread(fpath)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (RESIZE_TO, RESIZE_TO))
        all_features.append(get_landmarks(img, holistic))

    holistic.close()

    if not all_features:
        print(f"[skip] no valid frames in {sample_name}")
        return

    np.save(save_path, np.stack(all_features))


def main(frames_root, output_root, split):
    split_dir = os.path.join(frames_root, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"can't find {split_dir}")

    out_dir = os.path.join(output_root, split)
    os.makedirs(out_dir, exist_ok=True)

    # list all sample folders
    samples = sorted([
        os.path.join(split_dir, d)
        for d in os.listdir(split_dir)
        if os.path.isdir(os.path.join(split_dir, d))
    ])

    work_items = [(s, out_dir) for s in samples]

    print(f"Processing {split} split: {len(samples)} videos")
    print(f"Frame skip={FRAME_SKIP}, Workers={WORKERS}")

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        list(tqdm(
            pool.map(process_sample, work_items),
            total=len(work_items),
            desc=split,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe pose features from video frames"
    )
    parser.add_argument(
        "--frames-root", required=True,
        help="root dir containing train/dev/test frame folders"
    )
    parser.add_argument(
        "--output", default="data/features",
        help="where to save .npy files"
    )
    parser.add_argument(
        "--split", required=True,
        choices=["train", "dev", "test"],
    )
    args = parser.parse_args()
    main(args.frames_root, args.output, args.split)
