from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from piufeets.simfiles.catalog import build_simfile_index, get_simfiles_dir


def main() -> None:
    sim_dir = get_simfiles_dir()
    out_path = Path("docs/simfiles_index.json")
    index = build_simfile_index(sim_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    out_path.write_text(text, encoding="utf-8")
    size_kb = len(text.encode("utf-8")) / 1024.0
    print(f"Wrote {out_path} ({len(index['songs'])} songs, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
