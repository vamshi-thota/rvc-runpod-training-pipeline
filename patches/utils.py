import argparse
import glob
import json
import logging
import os
import subprocess
import sys
import shutil

import numpy as np
import torch
from scipy.io.wavfile import read

MATPLOTLIB_FLAG = False

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logger = logging


def load_checkpoint_d(checkpoint_path, combd, sbd, optimizer=None, load_opt=1):
    assert os.path.isfile(checkpoint_path)
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu")

    def go(model, bkey):
        saved_state_dict = checkpoint_dict[bkey]
        state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        new_state_dict = {}
        for k, v in state_dict.items():
            if k in saved_state_dict and saved_state_dict[k].shape == v.shape:
                new_state_dict[k] = saved_state_dict[k]
            else:
                logger.info("%s is not in the checkpoint or shape mismatch", k)
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict, strict=False)
        return model

    go(combd, "combd")
    go(sbd, "sbd")

    iteration = checkpoint_dict["iteration"]
    learning_rate = checkpoint_dict["learning_rate"]

    if optimizer is not None and load_opt == 1:
        optimizer.load_state_dict(checkpoint_dict["optimizer"])

    return sbd, optimizer, learning_rate, iteration


def load_checkpoint(checkpoint_path, model, optimizer=None, load_opt=1):
    assert os.path.isfile(checkpoint_path)
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu")

    saved_state_dict = checkpoint_dict["model"]
    state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()

    new_state_dict = {}
    for k, v in state_dict.items():
        if k in saved_state_dict and saved_state_dict[k].shape == v.shape:
            new_state_dict[k] = saved_state_dict[k]
        else:
            logger.info("%s is not in the checkpoint or shape mismatch", k)
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict, strict=False)

    iteration = checkpoint_dict["iteration"]
    learning_rate = checkpoint_dict["learning_rate"]

    if optimizer is not None and load_opt == 1:
        optimizer.load_state_dict(checkpoint_dict["optimizer"])

    return model, optimizer, learning_rate, iteration


def save_checkpoint(model, optimizer, learning_rate, iteration, checkpoint_path):
    state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save(
        {
            "model": state_dict,
            "iteration": iteration,
            "optimizer": optimizer.state_dict(),
            "learning_rate": learning_rate,
        },
        checkpoint_path,
    )


def summarize(writer, global_step, scalars={}, histograms={}, images={}, audios={}, audio_sampling_rate=22050):
    for k, v in scalars.items():
        writer.add_scalar(k, v, global_step)
    for k, v in histograms.items():
        writer.add_histogram(k, v, global_step)
    for k, v in images.items():
        writer.add_image(k, v, global_step, dataformats="HWC")
    for k, v in audios.items():
        writer.add_audio(k, v, global_step, audio_sampling_rate)


def latest_checkpoint_path(dir_path, regex="G_*.pth"):
    f_list = glob.glob(os.path.join(dir_path, regex))
    f_list.sort(key=lambda f: int("".join(filter(str.isdigit, f))))
    return f_list[-1]


# =========================
# 🔥 FIXED MATPLOTLIB CODE
# =========================

def plot_spectrogram_to_numpy(spectrogram):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib
        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        logging.getLogger("matplotlib").setLevel(logging.WARNING)

    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()

    canvas = FigureCanvas(fig)
    canvas.draw()

    buf = canvas.buffer_rgba()
    w, h = canvas.get_width_height()
    data = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]

    plt.close(fig)
    return data


def plot_alignment_to_numpy(alignment, info=None):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib
        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        logging.getLogger("matplotlib").setLevel(logging.WARNING)

    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(alignment.T, aspect="auto", origin="lower")
    fig.colorbar(im, ax=ax)

    if info:
        plt.xlabel(info)

    canvas = FigureCanvas(fig)
    canvas.draw()

    buf = canvas.buffer_rgba()
    w, h = canvas.get_width_height()
    data = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]

    plt.close(fig)
    return data


def load_wav_to_torch(full_path):
    sampling_rate, data = read(full_path)
    return torch.FloatTensor(data.astype(np.float32)), sampling_rate


def load_filepaths_and_text(filename, split="|"):
    with open(filename, encoding="utf-8") as f:
        return [line.strip().split(split) for line in f]


class HParams(dict):
    """
    Dict-based HParams required by RVC.
    """

    def __init__(self, **kwargs):
        super().__init__()
        for k, v in kwargs.items():
            if isinstance(v, dict):
                v = HParams(**v)
            self[k] = v

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value


def get_hparams(init=True):
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument("-se", "--save_every_epoch", type=int, required=True)
    parser.add_argument("-te", "--total_epoch", type=int, required=True)
    parser.add_argument("-pg", "--pretrainG", type=str, default="")
    parser.add_argument("-pd", "--pretrainD", type=str, default="")
    parser.add_argument("-g", "--gpus", type=str, default="0")
    parser.add_argument("-bs", "--batch_size", type=int, required=True)
    parser.add_argument("-e", "--experiment_dir", type=str, required=True)
    parser.add_argument("-sr", "--sample_rate", type=str, required=True)
    parser.add_argument("-sw", "--save_every_weights", type=str, default="0")
    parser.add_argument("-v", "--version", type=str, required=True)
    parser.add_argument("-f0", "--if_f0", type=int, required=True)
    parser.add_argument("-l", "--if_latest", type=int, required=True)
    parser.add_argument("-c", "--if_cache_data_in_gpu", type=int, required=True)

    args = parser.parse_args()

    experiment_dir = os.path.join("./logs", args.experiment_dir)
    config_path = os.path.join(experiment_dir, "config.json")

    with open(config_path, "r") as f:
        config = json.load(f)

    hparams = HParams(**config)
    hparams.name = args.experiment_dir
    hparams.model_dir = hparams.experiment_dir = experiment_dir
    hparams.save_every_epoch = args.save_every_epoch
    hparams.total_epoch = args.total_epoch
    hparams.pretrainG = args.pretrainG
    hparams.pretrainD = args.pretrainD
    hparams.version = args.version
    hparams.gpus = args.gpus
    hparams.train.batch_size = args.batch_size
    hparams.sample_rate = args.sample_rate
    hparams.if_f0 = args.if_f0
    hparams.if_latest = args.if_latest
    hparams.save_every_weights = args.save_every_weights
    hparams.if_cache_data_in_gpu = args.if_cache_data_in_gpu
    hparams.data.training_files = f"{experiment_dir}/filelist.txt"

    return hparams


def get_hparams_from_dir(model_dir):
    with open(os.path.join(model_dir, "config.json"), "r") as f:
        config = json.load(f)
    hparams = HParams(**config)
    hparams.model_dir = model_dir
    return hparams


def get_hparams_from_file(config_path):
    with open(config_path, "r") as f:
        config = json.load(f)
    return HParams(**config)


def check_git_hash(model_dir):
    return


def get_logger(model_dir, filename="train.log"):
    logger = logging.getLogger(os.path.basename(model_dir))
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s\t%(name)s\t%(levelname)s\t%(message)s"
    )

    os.makedirs(model_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(model_dir, filename))
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger

