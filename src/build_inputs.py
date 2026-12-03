"""What each model receives for a given mode."""
from .common import p

from .prompts import MODE_FLAGS


def build_inputs(seg, mode):
    """seg: row with video_path, muted_path, audio_path, frames_dir. -> dict used by the model wrappers."""
    t, a, v = MODE_FLAGS[mode]
    frames = sorted(str(f) for f in p(seg["frames_dir"]).glob("*.jpg")) if v else []
    return {
        "audio": str(p(seg["audio_path"])) if a else None,
        # TV uses the muted video so the model cannot hear; AV/TAV use the video that still has its audio
        "video": str(p(seg["muted_path"] if mode == "TV" else seg["video_path"])) if v else None,
        "video_has_audio": v and a,
        "frames": frames,
    }
