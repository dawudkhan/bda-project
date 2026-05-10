import csv
import subprocess
import logging
import tempfile
import os
from pathlib import Path
from typing import Optional, Dict, Tuple

# logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("ingest.log"),
    ],
)

log = logging.getLogger(__name__)

dataset_dir = "dataset"


def load_files():
    # get all csv files
    files = []
    for path in Path(dataset_dir).rglob("*.csv"):
        files.append(path)
        log.info(f"found file {path}")

    log.info(f"total files {len(files)}")
    return files


def validate_file(path: Path):
    # check file exists
    if not path.exists():
        log.error(f"file not found {path}")
        return False

    # check file is not empty
    if path.stat().st_size == 0:
        log.error(f"empty file {path}")
        return False

    # check file type
    if path.suffix.lower() != ".csv":
        log.error(f"invalid file type {path}")
        return False

    encodings = ["utf-8", "utf-8-sig", "iso-8859-1", "latin-1", "cp1252"]

    header = None
    row_count = 0
    detected_encoding = None

    for enc in encodings:
        try:
            with open(path, "r", encoding=enc, errors="strict") as f:
                reader = csv.reader(f)

                # read header
                header = next(reader, None)

                # count rows
                for _ in reader:
                    row_count += 1

            detected_encoding = enc
            break

        except:
            continue

    if detected_encoding is None:
        log.error(f"encoding failed {path}")
        return False

    if header is None:
        log.error(f"missing header {path}")
        return False

    log.info(f"encoding {detected_encoding} cols {len(header)} rows {row_count} {path}")
    return True


def get_partition_paths(path: Path):
    # Return single base HDFS directory for the file's category.
    # Metadata files go to metadata; usage->energy; weather->weather; else metadata.
    if path.name.lower() == "metadata.csv":
        return "/warehouse/raw/rewd/metadata/"

    category = None
    for part in path.parts:
        if part.lower() == "usage":
            category = "energy"
        elif part.lower() == "weather":
            category = "weather"

    if category is None:
        return "/warehouse/raw/rewd/metadata/"

    return f"/warehouse/raw/rewd/{category}/"


def process_and_upload(local_path: Path, base_hdfs_dir: str):
    """Read CSV, split rows by year/month, write temp CSVs per partition and upload them.

    If no date column or parsing fails, writes the full file to the `unpartitioned/` folder.
    """
    encodings = ["utf-8", "utf-8-sig", "iso-8859-1", "latin-1", "cp1252"]

    chosen_enc = None
    header = None
    date_col = None

    # detect encoding + header + date column
    for enc in encodings:
        try:
            with open(local_path, "r", encoding=enc, errors="strict") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if not header:
                    continue

                for i, col in enumerate(header):
                    if "date" in col.lower() or "time" in col.lower():
                        date_col = i
                        break

                chosen_enc = enc
                break
        except Exception:
            continue

    if chosen_enc is None or header is None:
        log.error(f"failed to read file for partitioning {local_path}")
        return False

    temp_handles: Dict[str, Tuple[str, object]] = {}
    rows_per_partition: Dict[str, int] = {}

    try:
        with open(local_path, "r", encoding=chosen_enc, errors="strict", newline="") as f:
            reader = csv.reader(f)
            # consume header
            hdr = next(reader, None)

            for row in reader:
                if not row:
                    continue

                part_key = "unpartitioned"

                if date_col is not None and date_col < len(row):
                    val = row[date_col].strip()
                    if len(val) >= 7 and "-" in val:
                        parts = val.split("-")
                        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                            y = parts[0]
                            m = parts[1].zfill(2)
                            part_key = f"{y}-{m}"

                if part_key not in temp_handles:
                    tmp = tempfile.NamedTemporaryFile(mode="w", delete=False, newline="", suffix=".csv", encoding=chosen_enc)
                    writer = csv.writer(tmp)
                    if hdr:
                        writer.writerow(hdr)
                    temp_handles[part_key] = (tmp.name, tmp)
                    rows_per_partition[part_key] = 0

                _, tmpfh = temp_handles[part_key]
                writer = csv.writer(tmpfh)
                writer.writerow(row)
                rows_per_partition[part_key] += 1

    finally:
        # close file handles
        for _, (_, fh) in temp_handles.items():
            try:
                fh.close()
            except Exception:
                pass

    # upload each partition file to its HDFS directory
    all_ok = True
    for key, (fname, _) in temp_handles.items():
        if key == "unpartitioned":
            hdfs_dir = os.path.join(base_hdfs_dir, "unpartitioned/")
        else:
            y, m = key.split("-")
            hdfs_dir = os.path.join(base_hdfs_dir, f"year={y}/month={m}/")

        try:
            subprocess.run(["hdfs", "dfs", "-mkdir", "-p", hdfs_dir], check=True)
            target = hdfs_dir.rstrip("/") + "/" + local_path.name
            subprocess.run(["hdfs", "dfs", "-put", "-f", fname, target], check=True)
            log.info(f"uploaded partition {key} rows={rows_per_partition.get(key,0)} to {target}")
        except Exception:
            log.error(f"upload failed for partition {key} {fname}")
            all_ok = False
        finally:
            try:
                os.remove(fname)
            except Exception:
                pass

    return all_ok


def upload_to_hdfs(local_path: Path, hdfs_dir: str):
    # create hdfs directory
    subprocess.run(["hdfs", "dfs", "-mkdir", "-p", hdfs_dir])

    target = hdfs_dir.rstrip("/") + "/" + local_path.name

    try:
        # upload file
        subprocess.run(
            ["hdfs", "dfs", "-put", "-f", str(local_path), target],
            check=True,
        )

        log.info(f"uploaded {local_path} to {target}")
        return True

    except:
        log.error(f"upload failed {local_path}")
        return False


def main():
    log.info("ingestion started")

    files = load_files()

    success = 0
    failed = 0

    for file_path in files:
        log.info(f"processing {file_path}")

        if not validate_file(file_path):
            failed += 1
            continue

        base_hdfs = get_partition_paths(file_path)

        # metadata files are uploaded as a single file to metadata path
        if file_path.name.lower() == "metadata.csv" or base_hdfs.endswith("metadata/"):
            if upload_to_hdfs(file_path, base_hdfs):
                success += 1
            else:
                failed += 1
        else:
            # process the file, split rows into partition files and upload each partition
            if process_and_upload(file_path, base_hdfs):
                success += 1
            else:
                failed += 1

    log.info(f"done success {success} failed {failed}")


if __name__ == "__main__":
    main()