# GPU Memory Bandwidth Profiler
 
A low-level GPU profiling tool for video ML workloads built with CUPTI, C++, Python.
 
Tells you **why** your AI model is slow on GPU — not just where — and gives you actionable fixes.

## What it does
 
```
# You write this:
with gpuprofiler.profile("yolo_run"):
    results = model(video_frames)
 
# You get this:
Layer: conv1    MEMORY-BOUND   bandwidth: 89% peak   L2 hit: 34%
  → Fix: switch tensor layout NCHW → NHWC. Expected speedup: 2.1×
 
Layer: bn1      COMPUTE-BOUND  SM occupancy: 78%
  → Fix: fuse with previous relu. Expected speedup: 1.4×
```
 
---
 
## Requirements
 
| Requirement | Version |
|-------------|---------|
| OS | Ubuntu 22.04 |
| GPU | NVIDIA GPU (tested on RTX 4070 Laptop) |
| NVIDIA Driver | 535+ |
| CUDA | 12.2 |
| Docker | 24+ |
| nvidia-container-toolkit | latest |
 
---

## Quick Start
 
### 1. Clone the repo
 
```bash
git clone https://github.com/YOUR_USERNAME/gpu-memory-profiler.git
cd gpu-memory-profiler
```
 
### 2. Verify your GPU is detected
 
```bash
nvidia-smi
```
 
You should see your GPU name and driver version. If not, install the driver:
 
```bash
sudo apt install nvidia-driver-535
sudo reboot
```
 
### 3. Install NVIDIA Container Toolkit
 
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
 
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
 
sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 4. Build the Docker image
 
```bash
docker build -t gpuprofiler-dev .
```
 
This takes 3–5 minutes on first run (downloads CUDA base image + PyTorch).
 
### 5. Enter the container
 
```bash
docker run --gpus all -it -v $(pwd):/workspace gpuprofiler-dev
```
 
project folder is mounted at `/workspace` inside the container.  
Files you create inside the container appear on your real disk — nothing is lost when you exit.
 
### 6. Verify the environment (inside container)
 
```bash
nvidia-smi                              # GPU visible
ls $CUPTI_DIR/include/cupti.h          # CUPTI headers present
ls $CUPTI_DIR/lib/libcupti.so          # CUPTI library present
python3 -c "import torch; print(torch.cuda.is_available())"  # True
```

---

## CUPTI Hello World
 
Reads raw GPU kernel names and memory copy timings directly from the CUDA driver.
 
### Compile
 
Inside the container:
 
```bash
cmake -B build -G Ninja .
cmake --build build
```
 
### Run
 
```bash
./build/cupti_hello
```
 
### Expected output
 
```
=== gpuprofiler : CUPTI hello world ===
 
MEMCPY  4194304 bytes   631 us
MEMCPY  4194304 bytes   710 us
KERNEL  _Z9vectorAddPKfS0_Pfi                       12 us  grid(4096,1,1)
MEMCPY  4194304 bytes  2183 us
 
Done. If you saw KERNEL/MEMCPY lines above, CUPTI works!
```


