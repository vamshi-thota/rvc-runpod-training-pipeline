import os
import traceback
import subprocess
import shutil

import numpy as np
import librosa


def _shutil_which(cmd):
    return shutil.which(cmd) is not None


def _ffmpeg_run(cmd):
    """
    Run ffmpeg command list, return (stdout, stderr), raise CalledProcessError on non-zero exit.
    """
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return proc.stdout, proc.stderr


def wav2(in_path_or_file, out_path_or_file, fmt):
    """
    Convert input audio -> output audio using ffmpeg.
    in_path_or_file: path string or file-like object
    out_path_or_file: path string or file-like object
    fmt: target format string (e.g. 'mp3','wav','m4a','ogg', 'f32le' for raw float)
    This function supports filesystem paths. For file-like objects, it requires bytes and uses temp files.
    """
    # require ffmpeg
    if not _shutil_which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg to use wav2.")

    # normalize format names for ffmpeg
    fmt_lower = fmt.lower()
    # If output is raw pcm f32le, use pcm_f32le codec and 'f32le' as container
    # For most other formats ffmpeg auto-detects from extension or -f flag.
    use_pipe = False

    # If inputs are file paths, run ffmpeg directly referencing them
    if isinstance(in_path_or_file, str) and isinstance(out_path_or_file, str):
        # build ffmpeg command
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", in_path_or_file]
        # handle special 'f32le' output
        if fmt_lower == "f32le":
            cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "40000", out_path_or_file]
        else:
            # set output container/codec based on extension or fmt
            cmd += [out_path_or_file]
        _ffmpeg_run(cmd)
        return

    # For file-like objects, use temporary files (safer and simpler)
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".in", delete=False) as t_in:
        # if in_path_or_file is bytes or BytesIO with bytes, write to temp
        if hasattr(in_path_or_file, "read"):
            data = in_path_or_file.read()
            if isinstance(data, str):
                data = data.encode()
            t_in.write(data)
            t_in.flush()
        else:
            raise RuntimeError("wav2 supports only path strings or file-like objects with .read() for now.")
        in_tmp = t_in.name

    try:
        with tempfile.NamedTemporaryFile(suffix=".out", delete=False) as t_out:
            out_tmp = t_out.name

        if fmt_lower == "f32le":
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", in_tmp,
                   "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "40000", out_tmp]
        else:
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", in_tmp, out_tmp]

        _ffmpeg_run(cmd)

        # write converted bytes into provided out_path_or_file if it's file-like
        if hasattr(out_path_or_file, "write"):
            with open(out_tmp, "rb") as fo:
                out_path_or_file.write(fo.read())
        else:
            # if out is a path string it was already written
            pass
    finally:
        try:
            os.remove(in_tmp)
        except Exception:
            pass
        try:
            os.remove(out_tmp)
        except Exception:
            pass


def _ffmpeg_to_f32le(path, sr):
    """
    Use ffmpeg to convert audio file to f32le PCM (mono) at sample rate sr.
    Returns a 1-D numpy.float32 array.
    """
    if not _shutil_which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg or use a conda package that provides it.")

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        path,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        raw = proc.stdout
        audio = np.frombuffer(raw, dtype=np.float32)
        return audio
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg conversion failed: {e.stderr.decode('utf-8', errors='replace')}")


def load_audio(file, sr):
    """
    Load an audio file and return a 1-D numpy.float32 array sampled at `sr`.
    Uses ffmpeg for robust format handling and consistent output.
    Falls back to librosa if ffmpeg fails.
    """
    # sanitize path string or handle non-string legacy input
    if not isinstance(file, str):
        # legacy handling: file tuple (sr, nparray) or similar
        try:
            audio = file[1] / 32768.0
            if len(audio.shape) == 2:
                audio = np.mean(audio, -1)
            return librosa.resample(audio, orig_sr=file[0], target_sr=sr)
        except Exception:
            raise RuntimeError("Unsupported in-memory audio format; expected file path.")

    path = file.strip().strip('"').strip("\n")

    if not os.path.exists(path):
        raise RuntimeError(f"You input a wrong audio path that does not exist: {path}")

    # Try ffmpeg-based conversion first
    try:
        audio = _ffmpeg_to_f32le(path, sr)
        return audio
    except Exception as e_ffmpeg:
        # fallback to librosa
        try:
            audio, orig_sr = librosa.load(path, sr=sr, mono=True)
            audio = audio.astype(np.float32)
            return audio
        except Exception as e_librosa:
            raise RuntimeError(
                "Both ffmpeg and librosa failed to load audio.\n"
                f"ffmpeg error: {e_ffmpeg}\n"
                f"librosa error: {e_librosa}\n"
                + traceback.format_exc()
            )
