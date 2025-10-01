# requires sam2 to be installed

python inference/reconstruct_omnimatte.py \
  --config.data.data_rootdir="examples" \
  --config.experiment.run_seqs="boys-beach,animator-draw" \
  --config.omnimatte.source_video_dir="results" \
  --config.experiment.save_path="results_optimization" \
  --config.data.sample_size="480x832"