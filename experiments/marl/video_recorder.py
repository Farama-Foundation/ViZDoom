import os
import tempfile

import imageio.v2 as imageio
import wandb


def write_frames_to_mp4(frames, path, fps: float) -> None:
    """Encode HWC uint8 frames to an mp4 file."""
    writer = imageio.get_writer(
        str(path),
        fps=float(fps),
        quality=8,
        macro_block_size=1,
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def log_wandb_video(path, key: str) -> None:
    """Log an mp4 file to the active wandb run."""
    run = getattr(wandb, "run", None)
    if run is None:
        print(f"[VideoLogger] no active wandb run, not uploading {key} ({path})")
        return
    payload = {key: wandb.Video(str(path), format="mp4")}
    try:
        env_steps = dict(run.summary).get("_env_steps")
        if env_steps is not None:
            payload["_env_steps"] = float(env_steps)
    except Exception:
        pass
    try:
        wandb.log(payload)
    except Exception as e:
        print(f"[VideoLogger] wandb log failed: {e}")


def record_and_log_wandb_video(frames, fps: float, key: str) -> None:
    """Encode frames to temp mp4 and log it to the active wandb run."""
    if not frames or getattr(wandb, "run", None) is None:
        return
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            temp_path = tmp.name
        write_frames_to_mp4(frames, temp_path, fps)
        log_wandb_video(temp_path, key)
    except Exception as e:
        print(f"[VideoLogger] video log failed: {e}")
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
