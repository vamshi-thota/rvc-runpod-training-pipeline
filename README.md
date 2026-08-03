# 🚀 RVC RunPod Training Pipeline

A RunPod-optimized deployment of the **Retrieval-Based Voice Conversion (RVC)** framework for training high-quality AI voice conversion models.

This repository provides a reproducible cloud training workflow, deployment automation, and compatibility improvements that simplify training RVC models on RunPod GPU instances.

> **Disclaimer**
>
> This project is built on top of the open-source Retrieval-Based Voice Conversion (RVC) framework. My contributions focus on deployment optimization, compatibility fixes, automation, and training workflow improvements for RunPod.

---

# Why I Built This

While training custom multilingual RVC voice models for film dubbing, I found that setting up RVC on cloud GPU providers required repetitive manual configuration and compatibility fixes.

This repository documents my optimized workflow for deploying and training RVC on **RunPod**, making the setup reproducible and easier to maintain.

---

# What's Different From the Original RVC?

This repository includes several improvements over the standard deployment workflow.

## Deployment

- Optimized for RunPod cloud GPUs
- Standardized environment configuration
- Automated installation using `setup_runpod.sh`

## Compatibility

- Improved FFmpeg-based audio loading
- Better audio preprocessing reliability
- Fixed compatibility issues with newer Matplotlib versions
- Improved checkpoint loading robustness

## Workflow

- Documented end-to-end cloud deployment process
- Standardized training configuration
- Organized custom patches separately for easy review

---

# Technologies

- Python
- PyTorch 2.1
- Retrieval-Based Voice Conversion (RVC)
- RMVPE
- FFmpeg
- Librosa
- NumPy
- FAISS
- CUDA 11.8

---

# Tested Environment

| Component | Value |
|-----------|-------|
| Platform | RunPod |
| Container | runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04 |
| Python | 3.10 |
| PyTorch | 2.1 |
| CUDA | 11.8 |
| GPU | RTX 3090 / RTX A5000 |

---

# Repository Structure

```
.
├── patches/
│   ├── audio.py
│   ├── preprocess.py
│   └── utils.py
│
├── setup_runpod.sh
├── README.md
├── .gitignore
└── ...
```

---

# Training Workflow

```
Dataset
   │
   ▼
Preprocessing
   │
   ▼
RMVPE Pitch Extraction
   │
   ▼
Feature Extraction
   │
   ▼
Model Training
   │
   ▼
Index Generation
   │
   ▼
Inference
```

---

# Getting Started

Clone the repository.

```bash
git clone https://github.com/vamshi-thota/rvc-runpod-training-pipeline.git
cd rvc-runpod-training-pipeline
```

Run the automated setup script.

```bash
chmod +x setup_runpod.sh
./setup_runpod.sh
```

The setup script will:

- Update the system packages
- Install required dependencies
- Download the RVC package
- Extract the project
- Install Python requirements
- Prepare the environment for training

Launch the RVC WebUI.

```bash
python infer-web.py
```

---

# My Contributions

This repository contains my work on:

- Optimizing RVC deployment for RunPod
- Creating an automated setup workflow
- Improving FFmpeg-based audio loading
- Adding fallback audio loading using Librosa
- Fixing Matplotlib compatibility for modern Python environments
- Improving preprocessing reliability
- Enhancing training stability
- Documenting a reproducible cloud training workflow

---

# Repository Notes

To keep the repository lightweight, the following are intentionally excluded:

- Training datasets
- Model checkpoints
- Generated weights
- Feature indexes
- Training logs
- Audio samples

---

# Acknowledgements

This project builds upon the open-source **Retrieval-Based Voice Conversion (RVC)** framework developed by the RVC community.

This repository focuses on deployment optimization, compatibility improvements, and cloud training workflow enhancements rather than replacing the original project.