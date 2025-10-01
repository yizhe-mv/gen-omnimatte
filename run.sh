# run the inference
export TOKENIZERS_PARALLELISM=false
# python inference/wan2.1_fun/predict_v2v.py \
#     --config.data.data_rootdir="examples" \
#     --config.experiment.run_seqs="boat-shore" \
#     --config.experiment.save_path="results_test" \
#     --config.video_model.model_name="/data/disk5/yizhe/Wan2.1-Fun-1.3B-InP" \
#     --config.video_model.transformer_path="/data/disk5/yizhe/GenerativeOmnimatte/wan2.1-v1.0-1.3b-transformer.safetensors"

python inference/cogvideox_fun/predict_v2v_backup.py \
    --config.data.data_rootdir="examples" \
    --config.experiment.run_seqs="boys-beach,animator-draw" \
    --config.experiment.save_path="results_test_cogvideox" \
    --config.video_model.model_name="/data/disk5/yizhe/CogVideoX-Fun-V1.5-5b-InP" \
    --config.video_model.transformer_path="/data/disk5/yizhe/GenerativeOmnimatte/cogvideox-v1.5-5b-transformer.safetensors"