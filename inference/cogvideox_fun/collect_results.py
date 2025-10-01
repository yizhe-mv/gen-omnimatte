from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np
import os
import sys
import glob
from omegaconf import OmegaConf
from IPython import embed
import json
from loguru import logger


import subprocess, shlex

def mp4_has_decode_errors(path: str) -> bool:
    # returns True if file has errors
    cmd = f'ffmpeg -v error -i {shlex.quote(path)} -f null -'
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return p.returncode != 0 or len(p.stderr) > 0  # stderr contains decode errors


def collect_results(dataset_key: str, delivery_index: str, yaml_path: str = "config/dataset.yaml"):
    """
    Collect and validate omnimatte video results for a given dataset and delivery index.
    
    Args:
        dataset_key: The dataset key (e.g., "0.05")
        delivery_index: The delivery index (e.g., "d1")
        yaml_path: Path to the dataset configuration YAML file
    
    Returns:
        dict: Statistics about the collection process
    """
    config = OmegaConf.load(yaml_path)

    df = pd.read_parquet(config["troveo_gold_parquet"][dataset_key][delivery_index])
    df.reset_index(drop=True, inplace=True)

    omnimatte_video_root = Path(config["troveo_omnimatte_video"][dataset_key][delivery_index])
    output_parquet = config["troveo_omnimatte_parquet"][dataset_key][delivery_index]
    Path(output_parquet).parent.mkdir(parents=True, exist_ok=True)

    df["omni_status"] = pd.NA
    for idx in tqdm(range(len(df))):
        row = df.iloc[idx]
        video_name = Path(row["path"]).stem
        omnimatte_video_folder = omnimatte_video_root / f"{video_name}"
        if not omnimatte_video_folder.exists():
            df.at[idx, "omni_status"] = "fail"
            logger.info(f"[Index {idx:05d}] omini video folder not exists")
        else:
            mask_label_map = json.loads(row['mask_label_map'])
            omni_video_name_list = ["fg=-1.mp4"]
            if len(mask_label_map) > 1:
                omni_video_name_list.extend([f"fg={i:02d}.mp4" for i in range(len(mask_label_map))])
                
            # check if all the omni videos are generated successfully
            omni_status = "success"
            for omni_video_name in omni_video_name_list:
                omni_video_path = omnimatte_video_folder / f"{omni_video_name}"
                if not (omni_video_path).exists() or mp4_has_decode_errors(omni_video_path.as_posix()):
                    omni_status = "fail"
                    logger.info(f"[Index {idx:05d}] omni video [{omni_video_name}] not exists or has decode errors")
                    break
            df.at[idx, "omni_status"] = omni_status
    
    success_mask = df["omni_status"] == "success"
    success_count = df[success_mask].shape[0]
    fail_count = df[~success_mask].shape[0]
    total_count = len(df)
    
    print(f"success: {success_count}   {success_count / total_count * 100:.2f}%")
    print(f"fail:    {fail_count}   {fail_count / total_count * 100:.2f}%")
    
    df.to_parquet(output_parquet)
    print(f"Saved output to {output_parquet}")
    
    return {
        "success_count": success_count,
        "fail_count": fail_count,
        "total_count": total_count,
        "success_rate": success_count / total_count * 100,
        "output_path": output_parquet
    }


if __name__ == "__main__":
    # Example usage
    results = collect_results(dataset_key="0.05", delivery_index="d3")
    results = collect_results(dataset_key="0.05", delivery_index="d4")
    results = collect_results(dataset_key="0.05", delivery_index="d5")
    results = collect_results(dataset_key="0.05", delivery_index="d6")

