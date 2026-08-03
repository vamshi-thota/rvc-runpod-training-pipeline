#!/bin/bash

apt update && apt upgrade -y
apt install -y git-lfs p7zip-full

wget https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/RVC1006Nvidia.7z -O RVC.7z

7z x RVC.7z

cd RVC

pip install -r requirements.txt

echo "Setup complete. Launch with:"
echo "python infer-web.py"