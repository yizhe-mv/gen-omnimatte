from dask import dataframe as ddf
import json
from pathlib import Path
from loguru import logger
from tqdm import tqdm
import glob
import decord
from IPython import embed
import numpy as np
import cv2


def compare_cogvideox_high_res_and_low_res():
    """
    Compare the results of cogvideox high res (768x1360) and low res (384x672)
    """
    parquet_file = "/data/local-node/mnt/mofs/segmentation_video/troveo_parquet/mask_coverage_dist_d1/0.05.parquet"
    df = ddf.read_parquet(parquet_file).compute()
    logger.info(f"Dataset has {len(df)} videos")
    dataset_name = "0.05"
    for data_index in tqdm(range(0, 10)):
        mask_label_map = json.loads(df.iloc[data_index]["mask_label_map"])
        mask_path = df.iloc[data_index]["mask_path"]
        mask_path_list = [f"{mask_path}/{k}.mp4" for k, v in mask_label_map.items()]
        input_video_path = df.iloc[data_index]["path"]
        background_prompt = df.iloc[data_index]["text_background"]
        save_path = f"results_test_cogvideox_{dataset_name}"
        video_low_res_path = glob.glob(f"{save_path}/{data_index:05d}-fps*_tuple.mp4")
        # load high res
        video_high_res_path = glob.glob(f"{save_path}_768x1360/{data_index:05d}-fps*.mp4")
        video_low_res_reader = decord.VideoReader(video_low_res_path[0])
        video_low_res = np.array(video_low_res_reader.get_batch(range(len(video_low_res_reader))))
        video_high_res_reader = decord.VideoReader(video_high_res_path[0])
        video_high_res = np.array(video_high_res_reader.get_batch(range(len(video_high_res_reader))))
        resized_video_high_res = []
        for frame in video_high_res:
            resized_video_high_res.append(cv2.resize(frame, (384, 672)))
        embed()
        exit()


if __name__ == "__main__":
    compare_cogvideox_high_res_and_low_res()
