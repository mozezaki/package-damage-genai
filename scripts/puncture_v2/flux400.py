"""Windows ComfyUI runner. Default action is a read-only preflight."""
import argparse
import ctypes
import json
import logging
import msvcrt
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from PIL import Image
from flux_plan import build_plan, payload

PROJECT = Path(__file__).resolve().parents[2]
STATE = PROJECT / "outputs/puncture_v2/flux400"
BASE = Path.home() / "AppData/Local/Comfy-Desktop/ComfyUI-Shared/output"
FOLDER = "ParcelPilot/Batch400"
SOURCE = BASE / FOLDER
DEST = Path.home() / "Desktop/Package_Datasets/FLUX syntethic images/Batch400/pending"
PLAN = build_plan(400, 20261224, "C")
MODEL = "flux3-image-klein-base-int8-convrot.safetensors"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LOG = logging.getLogger("flux400")


def api(route, data=None):
    req = urllib.request.Request("http://127.0.0.1:8188/" + route,
        None if data is None else json.dumps(data).encode(), {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=5) as response:
        return json.load(response)


def temperature():
    value = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits"], text=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
    t = int(value.strip())
    if not 1 <= t <= 120:
        raise ValueError("Invalid GPU temperature")
    return t


def idle():
    queue = api("queue")
    return not queue["queue_running"] and not queue["queue_pending"]


def cool():
    t = temperature()
    if t < 80:
        return
    LOG.warning("Cooling at %d C. Waiting for 74 C or lower.", t)
    for _ in range(120):
        time.sleep(5)
        if temperature() <= 74:
            return
    raise RuntimeError("Cooling timeout. Check airflow before restarting.")


def guard(pid):
    try:
        t = temperature()
        if t >= 84:
            raise RuntimeError(f"GPU reached {t} C")
        return t
    except Exception:
        # Only interrupt our own currently running prompt.
        if any(job[1] == pid for job in api("queue")["queue_running"]):
            api("interrupt", {"prompt_id": pid})
        raise


def verify(path, row):
    with Image.open(path) as im:
        im.load()
        graph = json.loads(im.info["prompt"])
        if (im.size != (1024, 1024) or im.convert("L").getextrema()[1] <= 30
                or graph["18:17"]["inputs"]["value"] != row["prompt"]
                or graph["18:5"]["inputs"]["text"] != row["negative"]
                or graph["18:7"]["inputs"]["seed"] != row["seed"]
                or graph["18:1"]["inputs"]["unet_name"] != MODEL):
            raise ValueError(f"Unexpected output: {path}")


def recover(row):
    target = DEST / (row["id"] + ".png")
    if target.exists():
        verify(target, row)
        return True
    for path in sorted(SOURCE.glob(row["id"] + "_*.png"), reverse=True):
        try:
            verify(path, row)
        except (OSError, ValueError, KeyError):
            LOG.warning("Skipping invalid ComfyUI output %s", path)
            continue
        tmp = target.with_suffix(".part")
        shutil.copyfile(path, tmp)
        verify(tmp, row)
        tmp.replace(target)
        return True
    return False


def generate(template, row):
    cool()
    if not idle():
        raise RuntimeError("ComfyUI is busy. Resume after the queue clears.")
    if recover(row):
        return False
    pid = api("prompt", payload(template, FOLDER, row))["prompt_id"]
    for _ in range(300):
        t = guard(pid)
        if idle():
            if not recover(row):
                raise RuntimeError(f"No valid PNG for {row['id']} after job {pid}. Check ComfyUI.")
            LOG.info("%s verified, %d C", row["id"], t)
            return True
        time.sleep(2)
    raise RuntimeError("Queue timeout. Check ComfyUI before restarting.")


def resume_job(template, row):
    # A lost POST response may still have queued work. Wait for an empty
    # queue and inspect the filesystem before resubmitting the same seed.
    for attempt in range(31):
        try:
            if attempt and not idle():
                time.sleep(10)
                continue
            return generate(template, row)
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            LOG.warning("Connection interrupted. Rechecking ComfyUI in 10 seconds.")
            time.sleep(10)
    raise RuntimeError("Connection recovery timed out. Relaunch to resume.")


def finish(shutdown, submitted):
    if not shutdown or not submitted:
        return
    LOG.warning("Shutdown in 120 seconds. Press Ctrl+C in this window to cancel.")
    for _ in range(24):
        time.sleep(5)
        if not idle():
            raise RuntimeError("New queue activity. Shutdown cancelled.")
    for row in PLAN:
        verify(DEST / (row["id"] + ".png"), row)
    if idle():
        subprocess.run(["shutdown.exe", "/s", "/t", "0"], check=True)


def run(template, shutdown):
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "runner.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        logging.getLogger().addHandler(logging.FileHandler(STATE / "run.log", encoding="utf8"))
        plan = STATE / "plan.json"
        if plan.exists() and json.loads(plan.read_text()) != PLAN:
            raise RuntimeError("Saved plan differs. Refusing to mix batches.")
        if not plan.exists():
            tmp = plan.with_suffix(".tmp")
            tmp.write_text(json.dumps(PLAN, indent=2))
            tmp.replace(plan)
        DEST.mkdir(parents=True, exist_ok=True)
        power = ctypes.windll.kernel32.SetThreadExecutionState
        if not power(0x80000001):
            raise RuntimeError("Could not prevent automatic sleep")
        try:
            submitted = False
            for i, row in enumerate(PLAN, 1):
                if recover(row):
                    continue
                LOG.info("%d/%d %s", i, len(PLAN), row["id"])
                submitted = resume_job(template, row) or submitted
            LOG.info("Verified %d images in %s", len(PLAN), DEST)
            finish(shutdown, submitted)
        finally:
            power(0x80000000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--shutdown", action="store_true")
    args = parser.parse_args()
    if args.shutdown and not args.run:
        parser.error("--shutdown requires --run")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with Image.open(BASE / "ParcelPilot/FLUX3_puncture_00001_.png") as template:
        graph = payload(template, FOLDER, PLAN[0])["prompt"]
        if graph["18:1"]["inputs"]["unet_name"] != MODEL:
            raise RuntimeError("Unexpected workflow model")
        LOG.info("GPU %d C. Prepared %d prompts.", temperature(), len(PLAN))
        if not DEST.parent.parent.is_dir() or shutil.disk_usage(BASE).free < 5 * 1024**3:
            raise RuntimeError("Check the dataset folder and allow 5 GiB free space.")
        try:
            ready = idle()
        except urllib.error.URLError:
            raise RuntimeError("Open ComfyUI on 127.0.0.1:8188 and try again.") from None
        if not ready:
            raise RuntimeError("ComfyUI queue busy. Wait for it to finish.")
        if args.run:
            run(template, args.shutdown)
        else:
            LOG.info("Preflight passed. No jobs submitted.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Cancelled. An active image may finish. No further jobs will be queued.")
    except Exception:
        LOG.exception("Stopped. Check ComfyUI on port 8188 and rerun to resume.")
        raise SystemExit(1)
