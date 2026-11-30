"""Extract the authors' benchmark archives into the evaluation layout."""
import argparse
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parent


def extract_zip(archive, data, dataset, required):
    if (data / dataset).exists():
        for entry in required:
            if not (data / dataset / entry).is_dir():
                raise ValueError(f"Incomplete extracted dataset at {data / dataset}")
        return
    with TemporaryDirectory(dir=data) as temp:
        temp = Path(temp)
        with zipfile.ZipFile(archive) as source:
            source.extractall(temp)
        matches = [path for path in [temp, *temp.iterdir()] if path.is_dir()
                   and all((path / folder).is_dir() for folder in required)]
        if len(matches) != 1:
            raise ValueError(f"Could not locate the expected folders in {archive.name}.")
        if matches[0] != temp:
            shutil.move(matches[0], data / dataset)
        else:
            (data / dataset).mkdir()
            for name in required:
                shutil.move(temp / name, data / dataset)


def prepare_pets(downloads, data):
    dest = data / "oxford-iiit-pet"
    if (dest / "images").is_dir() and (dest / "annotations" / "test.txt").is_file():
        return
    if dest.exists():
        raise ValueError(f"Incomplete extracted dataset at {dest}")
    with TemporaryDirectory(dir=data) as temp:
        temp = Path(temp)
        for name in ("images", "annotations"):
            with tarfile.open(downloads / f"pets-{name}.tar.gz", "r:gz") as source:
                source.extractall(temp, filter="data")
        if (len(list((temp / "images").glob("*.jpg"))) < 7349
                or not (temp / "annotations" / "test.txt").is_file()):
            raise ValueError("The official Oxford-IIIT Pet archives appear incomplete.")
        dest.mkdir()
        for name in ("images", "annotations"):
            shutil.move(temp / name, dest)


def prepare_pets_mirror(downloads, data):
    """Restore the official order using Oxford's lists and timm's image copies."""
    import pyarrow.parquet as parquet

    target = data / "oxford-iiit-pet"
    if target.is_dir():
        return
    with TemporaryDirectory(dir=data) as temp:
        dest = Path(temp) / target.name
        images, labels = dest / "images", dest / "annotations"
        images.mkdir(parents=True)
        labels.mkdir()
        wanted = {"annotations/trainval.txt", "annotations/test.txt"}
        with tarfile.open(downloads / "pets-annotations.tar.gz", "r|gz") as source:
            for member in source:
                if member.name in wanted:
                    (labels / Path(member.name).name).write_bytes(source.extractfile(member).read())
                    wanted.remove(member.name)
                if not wanted:
                    break
        expected_counts = {"train": 3680, "test": 3669}
        for name, annotations in (("train", "trainval.txt"), ("test", "test.txt")):
            expected = {line.split()[0] for line in (labels / annotations).read_text().splitlines()
                        if line.strip()}
            if len(expected) != expected_counts[name]:
                raise ValueError(f"Unexpected Oxford-IIIT Pet {name} annotation count.")
            archive = parquet.ParquetFile(downloads / "mirror" / f"pets-{name}.parquet")
            for batch in archive.iter_batches(batch_size=32, columns=["image_id", "image"]):
                for item in batch.to_pylist():
                    stem = Path(item["image_id"]).stem
                    if stem not in expected:
                        raise ValueError(f"Unexpected Oxford-IIIT Pet {name} image {stem}.")
                    (images / f"{stem}.jpg").write_bytes(item["image"]["bytes"])
                    expected.remove(stem)
            if expected:
                raise ValueError(f"Oxford-IIIT Pet {name} mirror is missing {len(expected)} images.")
        shutil.move(dest, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["pets-eurosat", "office-home"])
    parser.add_argument("--archives", type=Path, default=ROOT / "downloads")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--mirror", action="store_true", help="Use the timm and TorchGeo image mirrors")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    if args.benchmark == "office-home":
        extract_zip(args.archives / "OfficeHomeDataset_10072016.zip", args.data,
                    "OfficeHomeDataset_10072016", ("Product", "Real World"))
    else:
        (prepare_pets_mirror if args.mirror else prepare_pets)(args.archives, args.data)
        expected = ("AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
                    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake")
        data = args.data / "eurosat"
        data.mkdir(exist_ok=True)
        name = "mirror/EuroSAT.zip" if args.mirror else "EuroSAT_RGB.zip"
        extract_zip(args.archives / name, data, "2750", expected)


if __name__ == "__main__":
    main()
