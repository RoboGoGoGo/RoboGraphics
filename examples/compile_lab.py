"""Compile portable RoboAssets link meshes against the sibling RoboPhysics library."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from roboassets import lab_models
from robographics.laboratory import signature

ROOT = Path(__file__).resolve().parents[1]
PHYSICS = ROOT.parent / "robophysics"
VIEWER = PHYSICS / "robophysics/viewer_data"


def compile_models(work, output):
    source = lab_models.resources()["viewer_data/models.js"]
    if source != (VIEWER / "models.js").read_bytes():
        raise ValueError("Run RoboPhysics scripts/sync_assets.py before compiling")
    (work / "models.js").write_bytes(source)
    steps = json.loads((VIEWER / "previews/frames.json").read_bytes())
    catalog = {}
    with ZipFile(PHYSICS / "docs/replays.zip") as archive:
        for name in sorted(lab_models.names()):
            if name in ("team_push", "panda_reach", "scara_transfer"):
                continue  # The three robot recordings already contain their visual meshes.
            page = archive.read(name + ".html")
            data = page.split(b'type="application/json">')[1].split(b"</script>")[0]
            run = json.loads(data)["run"]
            if run["example"] != name:
                raise ValueError(name)
            catalog[name] = {"signature": signature(run), "step": steps[name]}
            (work / (name + ".json")).write_text(json.dumps(run))
    (work / "names.json").write_text(json.dumps(list(catalog)))
    subprocess.run(["node", Path(__file__).with_suffix(".cjs"), VIEWER, work], check=True)
    with ZipFile(output, "w") as archive:
        for name, info in catalog.items():
            data = (work / (name + ".lab")).read_bytes()
            meta = json.loads(data.split(b"\n", 1)[0])
            info.update(title=meta["title"], category=meta["category"])
            archive.writestr(ZipInfo(name + ".lab"), data, compress_type=ZIP_DEFLATED)
        archive.writestr(ZipInfo("catalog.json"), json.dumps(catalog), compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        destination = ROOT / "python/robographics/data/laboratory.zip"
        output = Path(folder) / destination.name
        compile_models(Path(folder), output)
        destination.write_bytes(output.read_bytes())
        print(destination)
