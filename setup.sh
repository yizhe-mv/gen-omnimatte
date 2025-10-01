
# update ffmpeg for video writing
conda remove ffmpeg
apt remove ffmpeg -y
wget https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
tar -xf ffmpeg-release-amd64-static.tar.xz
cd ffmpeg-*-static
mv ffmpeg ffprobe /usr/local/bin/
cd ../

pip install ninja==1.10.2
pip install -r requirements.txt

cd ../ && git clone https://github.com/facebookresearch/sam2.git && cd sam2
pip install -e .


pip install --upgrade --force-reinstall torch==2.5.1 torchvision==0.20.1  --index-url https://download.pytorch.org/whl/cu121
rm -rf /opt/conda/envs/pytorch/lib/python3.10/site-packages/numpy*
pip install --upgrade --force-reinstall numpy
pip3 install -U "xformers<=0.0.29"


# pip uninstall torch torchvision
python -m pip install --upgrade "nvidia-cudnn-cu12>=9,<10"
pip install --upgrade --force-reinstall torch==2.5.1 torchvision==0.20.1  --index-url https://download.pytorch.org/whl/cu121
#rm -rf /opt/conda/envs/pytorch/lib/python3.10/site-packages/numpy*
# pip install --upgrade --force-reinstall numpy

