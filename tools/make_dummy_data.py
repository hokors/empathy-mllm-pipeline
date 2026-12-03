"""Make 2 tiny fake videos (colour bars + changing tones) so the whole pipeline can be tested offline."""
import subprocess
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parent.parent
vdir = root / "data" / "videos"
vdir.mkdir(parents=True, exist_ok=True)
rows = []
for vid, typ, cand, dur, hz in [("vid01", "interview", "Candidate A", 25, 330), ("vid02", "vlog", "Candidate B", 23, 440)]:
    out = vdir / f"{vid}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=25:duration={dur}",
                    "-f", "lavfi", "-i", f"sine=frequency={hz}:duration={dur}", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(out)], check=True)
    rows.append(dict(video_id=vid, path=f"data/videos/{vid}.mp4", type=typ, candidate=cand))
pd.DataFrame(rows).to_csv(root / "data" / "videos.csv", index=False)
print("dummy videos written")
