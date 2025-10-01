from absl import app
from absl import flags
from ml_collections import config_flags
from loguru import logger
import json
import os
import sys
import glob
import cv2
import pprint
import numpy as np
import mediapy as media
import torch
from diffusers import (
    CogVideoXDDIMScheduler,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    PNDMScheduler,
)
from PIL import Image
from einops import rearrange, repeat
import av
import yaml

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
    os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))),
]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.models import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel, T5EncoderModel, T5Tokenizer
from videox_fun.pipeline import CogVideoXFunPipeline, CogVideoXFunInpaintPipeline
from videox_fun.utils.lora_utils import merge_lora, unmerge_lora
from videox_fun.utils.fp8_optimization import convert_weight_dtype_wrapper
from videox_fun.utils.utils import get_video_mask_input_v2, save_videos_grid, save_inout_row, get_video_mask_validation
from videox_fun.dist import set_multi_gpus_devices

import argparse
import importlib.util
import sys
import dask.dataframe as ddf
from pathlib import Path
import decord
from tqdm import tqdm
from IPython import embed

if __name__ == "__main__":
    FLAGS = flags.FLAGS
    config_flags.DEFINE_config_file("config", "config/default_cogvideox.py", "Path to the python config file")


def get_chunk(input_list, total_chunks, chunk_index):
    # Calculate the size of each chunk
    chunk_size = len(input_list) // total_chunks
    remainder = len(input_list) % total_chunks

    start = 0
    for i in range(total_chunks):
        # Calculate the end index for the current chunk
        end = start + chunk_size + (1 if i < remainder else 0)

        # If the current index matches the desired chunk index, return the chunk
        if i == chunk_index:
            return input_list[start:end]

        # Update the start index for the next chunk
        start = end

    # If the chunk_index is out of range, raise an error
    raise IndexError(
        f"Chunk index out of range, input list: {len(input_list)}  total_chunks: {total_chunks}, chunk_index: {chunk_index}"
    )


def save_video_from_frames(frames, output_file, fps=30, lossless=False, codec="h264", high_quality=False):
    # Create a new video file
    container = av.open(output_file, mode="w")

    if codec == "h264":
        # av doesn't support float fps, so we round it
        stream = container.add_stream("h264", rate=round(fps))

        if lossless:
            # Set encoding options for lossless mode
            stream.codec_context.options = {
                "crf": "0",  # Constant Rate Factor set to 0 for lossless quality
                "preset": "ultrafast",  # Preset to reduce encoding time
            }
        elif high_quality:
            stream.codec_context.options = {
                "crf": "16",  # high quality
                "preset": "ultrafast",  # Preset to reduce encoding time
            }

    elif codec == "h265":
        stream = container.add_stream("hevc", rate=round(fps))
        if lossless:
            # Set encoding options for HEVC lossless mode
            stream.codec_context.options = {
                "x265-params": "lossless=1",  # Set x265-params to enable lossless mode
                "preset": "ultrafast",  # Optional: set a faster preset to reduce encoding time
            }
    else:
        raise ValueError(f"Unsupported codec: {codec}")
    stream.pix_fmt = "yuv420p"
    stream.width = frames[0].shape[1]
    stream.height = frames[0].shape[0]
    # bitrate="500k"
    # stream.bit_rate = int(bitrate[:-1]) * 1000  # Convert '500k' to 500000

    for frame in frames:
        # Convert the frame to an AVFrame
        if frame.ndim == 2:
            frame = np.stack((frame, frame, frame), axis=-1)
        av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for packet in stream.encode(av_frame):
            container.mux(packet)

    # Flush the stream
    for packet in stream.encode():
        container.mux(packet)

    # Close the file
    container.close()


def load_pipeline(config):
    model_name = config.video_model.model_name
    weight_dtype = config.system.weight_dtype
    device = set_multi_gpus_devices(config.system.ulysses_degree, config.system.ring_degree)

    transformer = CogVideoXTransformer3DModel.from_pretrained(
        model_name,
        subfolder="transformer",
        low_cpu_mem_usage=True,
        torch_dtype=(
            torch.float8_e4m3fn if config.system.gpu_memory_mode == "model_cpu_offload_and_qfloat8" else weight_dtype
        ),
        use_vae_mask=config.video_model.use_vae_mask,
        stack_mask=config.video_model.stack_mask,
    ).to(weight_dtype)

    if config.video_model.transformer_path:
        logger.info(f"Load transformer from checkpoint: {config.video_model.transformer_path}")
        if config.video_model.transformer_path.endswith("safetensors"):
            from safetensors.torch import load_file, safe_open

            state_dict = load_file(config.video_model.transformer_path)
        else:
            state_dict = torch.load(config.video_model.transformer_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        param_name = "patch_embed.proj.weight"

        if (config.video_model.use_vae_mask or config.video_model.stack_mask) and state_dict[param_name].size(
            1
        ) != transformer.state_dict()[param_name].size(1):
            logger.info(
                "patch_embed.proj.weight size does not match the custom transformer "
                + f"{config.video_model.transformer_path}"
            )
            latent_ch = 16
            feat_scale = 8
            feat_dim = int(latent_ch * feat_scale)
            old_total_dim = state_dict[param_name].size(1)
            new_total_dim = transformer.state_dict()[param_name].size(1)
            transformer.state_dict()[param_name][:, :feat_dim] = state_dict[param_name][:, :feat_dim]
            transformer.state_dict()[param_name][:, -feat_dim:] = state_dict[param_name][:, -feat_dim:]
            for i in range(feat_dim, new_total_dim - feat_dim, feat_scale):
                transformer.state_dict()[param_name][:, i : i + feat_scale] = state_dict[param_name][
                    :, feat_dim:-feat_dim
                ]
            state_dict[param_name] = transformer.state_dict()[param_name]

        m, u = transformer.load_state_dict(state_dict, strict=False)
        logger.info(f"missing keys: {len(m)}, unexpected keys: {len(u)}")

    # Get Vae
    vae = AutoencoderKLCogVideoX.from_pretrained(model_name, subfolder="vae").to(weight_dtype)

    if config.video_model.vae_path:
        logger.info(f"Load VAE from checkpoint: {config.video_model.vae_path}")
        if config.video_model.vae_path.endswith("safetensors"):
            from safetensors.torch import load_file, safe_open

            state_dict = load_file(config.video_model.vae_path)
        else:
            state_dict = torch.load(config.video_model.vae_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = vae.load_state_dict(state_dict, strict=False)
        logger.info(f"missing keys: {len(m)}, unexpected keys: {len(u)}")

    # Get tokenizer and text_encoder
    tokenizer = T5Tokenizer.from_pretrained(model_name, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(model_name, subfolder="text_encoder", torch_dtype=weight_dtype)
    Choosen_Scheduler = scheduler_dict = {
        "Euler": EulerDiscreteScheduler,
        "Euler A": EulerAncestralDiscreteScheduler,
        "DPM++": DPMSolverMultistepScheduler,
        "PNDM": PNDMScheduler,
        "DDIM_Cog": CogVideoXDDIMScheduler,
        "DDIM_Origin": DDIMScheduler,
    }[config.video_model.sampler_name]
    scheduler = Choosen_Scheduler.from_pretrained(model_name, subfolder="scheduler")

    # load pipeline
    if transformer.config.in_channels != vae.config.latent_channels:
        pipeline = CogVideoXFunInpaintPipeline(
            vae=vae,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            transformer=transformer,
            scheduler=scheduler,
        )
    else:
        pipeline = CogVideoXFunPipeline(
            vae=vae,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            transformer=transformer,
            scheduler=scheduler,
        )

    if config.system.ulysses_degree > 1 or config.system.ring_degree > 1:
        transformer.enable_multi_gpus_inference()

    if config.system.gpu_memory_mode == "sequential_cpu_offload":
        pipeline.enable_sequential_cpu_offload(device=device)
    elif config.system.gpu_memory_mode == "model_cpu_offload_and_qfloat8":
        convert_weight_dtype_wrapper(transformer, weight_dtype)
        pipeline.enable_model_cpu_offload(device=device)
    elif config.system.gpu_memory_mode == "model_cpu_offload":
        pipeline.enable_model_cpu_offload(device=device)
    else:
        pipeline.to(device=device)

    generator = torch.Generator(device=device).manual_seed(config.system.seed)

    if config.video_model.lora_path:
        pipeline = merge_lora(pipeline, config.video_model.lora_path, config.video_model.lora_weight, device=device)

    return pipeline, vae, generator


def run_inference(config, pipeline, vae, generator, input_data_dict, keep_fg_ids=[-1], debug=False):
    if "save_video_name" in input_data_dict:
        save_video_name = input_data_dict["save_video_name"]
    else:
        input_video_name = input_data_dict["seq_name"]
        save_video_name = f"{input_video_name}-fg=" + "_".join([f"{i:02d}" for i in keep_fg_ids])

    # if config.experiment.skip_if_exists and sorted(
    #     list(glob.glob(os.path.join(config.experiment.save_path, f"{save_video_name}*.mp4")))
    # ):
    #     logger.debug(f"Skipping {save_video_name} as it already exists")
    #     return

    video_length = config.data.max_video_length
    video_length = (
        int((video_length - 1) // vae.config.temporal_compression_ratio * vae.config.temporal_compression_ratio) + 1
        if video_length != 1
        else 1
    )
    logger.debug(f"Video length: {video_length}")
    sample_size = config.data.sample_size
    sample_size = (int(sample_size.split("x")[0]), int(sample_size.split("x")[1]))
    if not config.experiment.validation:
        input_video, input_video_mask, prompt, _ = get_video_mask_input_v2(
            input_data_dict=input_data_dict,
            sample_size=sample_size,
            keep_fg_ids=keep_fg_ids,
            max_video_length=video_length,
            temporal_window_size=config.video_model.temporal_window_size,
            data_rootdir=config.data.data_rootdir,
            use_trimask=config.video_model.use_trimask,
            dilate_width=config.data.dilate_width,
        )

    else:
        input_video, input_video_mask, prompt = get_video_mask_validation(
            input_video_name,
            sample_size=sample_size,
            max_video_length=video_length,
            temporal_window_size=config.video_model.temporal_window_size,
            data_rootdir=config.data.data_rootdir,
            use_trimask=config.video_model.use_trimask,
            dilate_width=config.data.dilate_width,
        )

    # vae experiment
    if config.experiment.skip_unet:
        if config.experiment.mask_to_vae:
            input_video = input_video_mask.repeat(1, 3, 1, 1, 1)

    with torch.no_grad():
        sample = pipeline(
            prompt,
            num_frames=config.video_model.temporal_window_size,
            negative_prompt=config.video_model.negative_prompt,
            height=sample_size[0],
            width=sample_size[1],
            generator=generator,
            guidance_scale=config.video_model.guidance_scale,
            num_inference_steps=config.video_model.num_inference_steps,
            video=input_video,
            mask_video=input_video_mask,
            strength=config.video_model.denoise_strength,
            use_trimask=config.video_model.use_trimask,
            zero_out_mask_region=config.video_model.zero_out_mask_region,
            skip_unet=config.experiment.skip_unet,
            use_vae_mask=config.video_model.use_vae_mask,
            stack_mask=config.video_model.stack_mask,
        ).videos

    if not os.path.exists(config.experiment.save_path):
        os.makedirs(config.experiment.save_path, exist_ok=True)

    index = (
        len(
            [
                path
                for path in os.listdir(config.experiment.save_path)
                if path.endswith("_tuple.mp4") and path.startswith(save_video_name)
            ]
        )
        + 1
    )
    # prefix = save_video_name + f"-{index:04d}"
    prefix = save_video_name
    if video_length == 1:
        save_sample_path = os.path.join(config.experiment.save_path, prefix + f".png")

        image = sample[0, :, 0]
        image = image.transpose(0, 1).transpose(1, 2)
        image = (image * 255).numpy().astype(np.uint8)
        image = Image.fromarray(image)
        image.save(save_sample_path)
    else:
        video_path = os.path.join(config.experiment.save_path, prefix + ".mp4")
        frames = rearrange(sample, "b c t h w -> (t b) h w c")
        frames = (frames.clip(0, 1) * 255).numpy().astype(np.uint8)
        save_video_from_frames(frames, video_path, fps=config.data.fps, codec="h264", high_quality=True)
        if debug:
            save_inout_row(input_video, input_video_mask, sample, video_path[:-4] + "_tuple.mp4", fps=config.data.fps)


def load_config(config_path):
    """Dynamically load a Python configuration file as a module."""
    spec = importlib.util.spec_from_file_location("config_module", config_path)
    config_module = importlib.util.module_from_spec(spec)
    sys.modules["config_module"] = config_module
    spec.loader.exec_module(config_module)
    return config_module


def main():
    parser = argparse.ArgumentParser(description="WAN Config Runner")
    parser.add_argument(
        "--config", type=str, default="config/default_cogvideox.py", help="Path to the python config file"
    )
    args = parser.parse_args()
    mod = load_config(args.config)
    config = mod.get_config()
    print("Loaded config from:", args.config)
    print("Config object:", config)

    config.video_model.model_name = "/data/disk5/yizhe/CogVideoX-Fun-V1.5-5b-InP"
    config.video_model.transformer_path = (
        # "/data/disk5/yizhe/GenerativeOmnimatte/wan2.1-v1.0-1.3b-transformer.safetensors"
        "/data/disk5/yizhe/GenerativeOmnimatte/cogvideox-v1.5-5b-transformer.safetensors"
    )
    # https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V
    # Min(W, H) = 768
    # 768 ≤ Max(W, H) ≤ 1360
    # Max(W, H) % 16 = 0

    # config.data.sample_size = "768x1360"
    pp = pprint.PrettyPrinter(depth=4)
    pp.pprint(config.to_dict())
    parquet_file_dict = {
        # "0.3": "/data/local-node/mnt/mofs/segmentation_video/troveo_parquet/mask_coverage_dist_d1/0.3.parquet",
        # "0.25": "/data/local-node/mnt/mofs/segmentation_video/troveo_parquet/mask_coverage_dist_d1/0.25.parquet",
        # "0.2": "/data/local-node/mnt/mofs/segmentation_video/troveo_parquet/mask_overage_dist_d1/0.2.parquet",
        # "0.15": "/data/local-node/mnt/mofs/segmentation_video/troveo_parquet/mask_coverage_dist_d1/0.15.parquet",
        # "0.1": "/data/local-node/mnt/mofs/segmentation_video/troveo_parquet/mask_coverage_dist_d1/0.1.parquet",
        "0.05": "/data/local-node/mnt/mofs/segmentation_video/troveo_parquet/mask_coverage_dist_d1/0.05.parquet",
    }

    pipeline, vae, generator = load_pipeline(config)
    for dataset_name, parquet_file in parquet_file_dict.items():
        # config.experiment.save_path = f"results_test_cogvideox_{dataset_name}_{config.data.sample_size}"
        config.experiment.save_path = f"results_test_cogvideox_{dataset_name}"
        df = ddf.read_parquet(parquet_file).compute()
        logger.info(f"Dataset {dataset_name} has {len(df)} videos")

        for data_index in tqdm(range(6, 10)):
            mask_label_map = json.loads(df.iloc[data_index]["mask_label_map"])
            mask_path = df.iloc[data_index]["mask_path"]
            mask_path_list = [f"{mask_path}/{k}.mp4" for k, v in mask_label_map.items()]
            input_video_path = df.iloc[data_index]["path"]
            background_prompt = df.iloc[data_index]["text_background"]

            v = decord.VideoReader(input_video_path)
            input_video_fps = int(v.get_avg_fps())
            logger.info(f"Input video FPS: {input_video_fps}")
            config.data.fps = input_video_fps

            # embed()
            # TODO: text_background is too long, need to be rewriten to be a shorter one

            fg_ids = [-1]
            if len(mask_path_list) > 1:
                fg_ids.extend(list(range(len(mask_path_list))))

            seq_name = f"{data_index:05d}" + f"-fps={input_video_fps}"
            seq_fg_to_run = []
            for fg_id in fg_ids:
                seq_fg_to_run.append((seq_name, [fg_id]))

            input_data_dict = {
                "input_video_path": input_video_path,
                "mask_path_list": mask_path_list,
                "seq_name": seq_name,
                "background_prompt": background_prompt,
            }

            for seq_name, fg_id in seq_fg_to_run:
                logger.info(f"Sequence to run: {seq_name}, fgs to keep: {fg_id}")

                def _run_inference():
                    run_inference(
                        config=config,
                        pipeline=pipeline,
                        vae=vae,
                        generator=generator,
                        # input_video_name=seq_name,
                        input_data_dict=input_data_dict,
                        keep_fg_ids=fg_id,
                        debug=True,
                    )

                if config.system.allow_skipping_error:
                    try:
                        _run_inference()
                    except Exception as e:
                        logger.info(f"Error in {seq_name}, {fg_id}: {e}")
                        continue
                else:
                    _run_inference()


def large_scale_inference(dataset_name="troveo", ratio="0.1", delivery_index=0):
    parser = argparse.ArgumentParser(description="CogVideoX Config Runner")
    parser.add_argument(
        "--config", type=str, default="config/default_cogvideox.py", help="Path to the python config file"
    )
    parser.add_argument("--curr_thread", default=0, type=int, help="The current thread number")
    parser.add_argument("--total_thread", default=1, type=int, help="The total number of threads")
    args = parser.parse_args()

    mod = load_config(args.config)
    config = mod.get_config()
    print("Loaded config from:", args.config)
    print("Config object:", config)

    config.video_model.model_name = "/data/disk5/yizhe/CogVideoX-Fun-V1.5-5b-InP"
    config.video_model.transformer_path = (
        # "/data/disk5/yizhe/GenerativeOmnimatte/wan2.1-v1.0-1.3b-transformer.safetensors"
        "/data/disk5/yizhe/GenerativeOmnimatte/cogvideox-v1.5-5b-transformer.safetensors"
    )

    pp = pprint.PrettyPrinter(depth=4)
    pp.pprint(config.to_dict())
    with open(f"config/dataset.yaml", "r") as f:
        dataset_config = yaml.load(f, Loader=yaml.FullLoader)
    parquet_file = dataset_config[f"{dataset_name}_gold_parquet"][ratio][f"d{delivery_index}"]
    output_dir = dataset_config[f"{dataset_name}_omnimatte_video"][ratio][f"d{delivery_index}"]
    jsonl_file = f"{output_dir}.jsonl" # jsonl file for tracking the progress
    
    # Read existing progress from JSONL file
    processed_indices = set()
    if os.path.exists(jsonl_file):
        with open(jsonl_file, "r") as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    if "idx" in data:
                        processed_indices.add(data["idx"])
                except json.JSONDecodeError:
                    continue
        logger.info(f"Found {len(processed_indices)} already processed indices in {jsonl_file}")
    else:
        logger.info(f"No existing progress file found at {jsonl_file}")
    
    logger.add(f"{output_dir}_logs/{args.curr_thread:02d}_of_{args.total_thread:02d}.log", level="INFO")
    logger.info(f"Parquet file: {parquet_file}")
    logger.info(f"Output directory: {output_dir}")

    df = ddf.read_parquet(parquet_file).compute()
    logger.info(f"Dataset {dataset_name} has {len(df)} videos")

    index_list_curr_chunk = get_chunk(list(range(len(df))), args.total_thread, args.curr_thread)
    
    # Remove already processed indices
    original_count = len(index_list_curr_chunk)
    index_list_curr_chunk = [idx for idx in index_list_curr_chunk if idx not in processed_indices]
    skipped_count = original_count - len(index_list_curr_chunk)
    
    logger.info(f"Thread {args.curr_thread} processing {len(index_list_curr_chunk)} partitions (skipped {skipped_count} already processed)")

    pipeline, vae, generator = load_pipeline(config)

    for idx, data_index in tqdm(enumerate(index_list_curr_chunk), total=len(index_list_curr_chunk)):
        mask_label_map = json.loads(df.iloc[data_index]["mask_label_map"])
        mask_path = df.iloc[data_index]["mask_path"]
        mask_path_list = [f"{mask_path}/{k}.mp4" for k, v in mask_label_map.items()]
        input_video_path = df.iloc[data_index]["path"]
        background_prompt = df.iloc[data_index]["text_background"]
        config.experiment.save_path = output_dir + f"/{Path(input_video_path).stem}"

        logger.info(f"Processing video {idx} of {len(index_list_curr_chunk)}: data_index={data_index}")

        v = decord.VideoReader(input_video_path)
        input_video_fps = int(v.get_avg_fps())
        logger.info(f"Input video FPS: {input_video_fps}")
        config.data.fps = input_video_fps
        # embed()
        # TODO: text_background is too long, need to be rewriten to be a shorter one

        fg_ids = [-1]
        if len(mask_path_list) > 1:
            fg_ids.extend(list(range(len(mask_path_list))))

        seq_name = ""
        seq_fg_to_run = []
        for fg_id in fg_ids:
            seq_fg_to_run.append((seq_name, [fg_id]))

        input_data_dict = {
            "input_video_path": input_video_path,
            "mask_path_list": mask_path_list,
            "seq_name": seq_name,
            "background_prompt": background_prompt,
        }

        for seq_name, fg_id in seq_fg_to_run:
            logger.info(f"Sequence to run: {seq_name}, fgs to keep: {fg_id}")
            input_data_dict["save_video_name"] = f"fg={fg_id[0]:02d}"

            def _run_inference():
                run_inference(
                    config=config,
                    pipeline=pipeline,
                    vae=vae,
                    generator=generator,
                    # input_video_name=seq_name,
                    input_data_dict=input_data_dict,
                    keep_fg_ids=fg_id,
                )

            if config.system.allow_skipping_error:
                try:
                    _run_inference()
                except Exception as e:
                    logger.info(f"Error in {config.experiment.save_path}, {fg_id}: {e}")
                    continue
            else:
                _run_inference()
            with open(jsonl_file, "a") as f:
                f.write(json.dumps({"idx": data_index, "save_path": config.experiment.save_path}) + "\n")


if __name__ == "__main__":
    #main()
    large_scale_inference(dataset_name="protege", ratio="0.05", delivery_index=2)
    # large_scale_inference(dataset_name="protege", ratio="0.05", delivery_index=3)
    # large_scale_inference(dataset_name="protege", ratio="0.05", delivery_index=4)
    # large_scale_inference(dataset_name="protege", ratio="0.05", delivery_index=5)
    # large_scale_inference(dataset_name="protege", ratio="0.05", delivery_index=6)
    # large_scale_inference(dataset_name="protege", ratio="0.05", delivery_index=7)
    # large_scale_inference(dataset_name="protege", ratio="0.05", delivery_index=8)
    # large_scale_inference(dataset_name="protege", ratio="0.05", delivery_index=9)
