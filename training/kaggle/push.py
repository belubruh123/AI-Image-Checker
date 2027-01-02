"""Run a stage of the training on Kaggle as a private notebook, and bring the results back.

    pip install kaggle
    export KAGGLE_API_TOKEN=...            a token from https://www.kaggle.com/settings
    python push.py run speed               start a stage (see STAGES)
    python push.py status speed
    python push.py live speed              the output so far
    python push.py log speed               the output of a finished stage
    python push.py fetch speed FOLDER      download what the stage saved
    python push.py queue data0 data1 ...   run stages one after another; stops at the first that fails
    python push.py after data0 data1 merge wait for stages that are running, then run the last one
"""
import base64
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import requests
from kagglesdk import KaggleClient
from kagglesdk.kernels.types import kernels_api_service as api

HERE = Path(__file__).resolve().parent
PREFIX = "aidet-"
OWNER = HERE.parent.parent / "data" / "kaggle_owner"  # not in the repository
DATA = ["data0", "data1", "data2", "data3", "data4", "data5"]
MORE = [*DATA, "data6", "merge2"]  # the same with newer generators
MOST = [*DATA, "data6", "data7", "merge3"]  # and with more of the two most used ones
SCRIPTS = {"merge2": "merge2", "merge3": "merge2", "teacher2": "teacher2", "teacher3": "teacher2", "baseline": "locked"}
# stage: (GPU, hours at most, earlier stages whose output it needs)
STAGES = {
    "speed": (True, 0.5, []),
    **{d: (False, 11, []) for d in DATA},
    "merge": (True, 3, DATA),
    "data6": (False, 11, []),
    "merge2": (False, 3, [*DATA, "data6", "merge"]),
    "data7": (False, 11, []),
    "merge3": (False, 3, [*DATA, "data6", "data7", "merge2"]),
    "teacher": (True, 8, [*DATA, "merge"]),
    **{f"{net}{k}": (True, 5, [*DATA, "merge", "teacher", *([f"{net}{k - 1}"] if k > 1 else [])])
       for net in ("student", "vit", "vitfast", "cnx") for k in (1, 2, 3)},
    "teacher2": (True, 5, [*MORE, "teacher"]),
    "vit3": (True, 5, [*MORE, "teacher2", "vit2"]),
    "teacher3": (True, 5, [*MOST, "teacher2"]),
    "post": (True, 8, [*MOST, "teacher3", "vit3"]),
    "final": (True, 2, [*MOST, "vit3", "post"]),
    "baseline": (True, 4, MOST),
    "locked": (True, 4, [*MOST, "baseline", "final"]),  # once, when the model is final
}
START = '''import base64, io, os, subprocess, sys, tarfile
os.makedirs("/tmp/code", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("""{code}"""))).extractall("/tmp/code")
sys.exit(subprocess.run(["bash", "kaggle/{script}", *{args}], cwd="/tmp/code").returncode)
'''


def kernels():
    return KaggleClient().kernels.kernels_api_client


def code():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        for f in [*HERE.parent.glob("*.py"), *HERE.parent.glob("*.sh"), *HERE.glob("*.sh"), *HERE.glob("*.py")]:
            tar.add(f, arcname=str(f.relative_to(HERE.parent)))
    return base64.b64encode(buf.getvalue()).decode()


def owner():
    """The account name. Kaggle tells it when it accepts the first notebook."""
    return os.environ.get("KAGGLE_USERNAME") or (OWNER.read_text().strip() if OWNER.exists() else None)


def run(stage):
    gpu, hours, needs = STAGES[stage]
    me = owner()
    name = SCRIPTS.get(stage, stage.rstrip("0123456789"))
    script = ("student" if name in ("vit", "vitfast", "cnx") else name) + ".sh"
    r = api.ApiSaveKernelRequest()
    if me:  # the first notebook is named by its title alone
        r.slug = f"{me}/{PREFIX}{stage}"
    r.new_title = f"{PREFIX}{stage}"
    r.text = START.format(code=code(), script=script, args=json.dumps([stage]))
    r.language, r.kernel_type = "python", "script"
    r.is_private, r.enable_internet, r.enable_gpu, r.enable_tpu = True, True, gpu, False
    if gpu:
        r.machine_shape = "NvidiaTeslaT4"
    r.session_timeout_seconds = int(hours * 3600)
    r.kernel_data_sources = [f"{me}/{PREFIX}{n}" for n in needs]
    answer = kernels().save_kernel(r)
    if answer.error or answer.invalid_kernel_sources:
        raise SystemExit(f"refused: {answer.error} {answer.invalid_kernel_sources}")
    OWNER.write_text(answer.ref.split("/")[-2])
    print(answer.ref, "version", answer.version_number, answer.url)


def about(request, stage):
    request.user_name, request.kernel_slug = owner(), PREFIX + stage
    return request


def state(stage):
    s = kernels().get_kernel_session_status(about(api.ApiGetKernelSessionStatusRequest(), stage))
    return str(s.status).split(".")[-1], s.failure_message or ""


def status(stage):
    print(*state(stage))


def patiently(action, *args, minutes=30):
    """Retry through network trouble and while another notebook still holds the only slot."""
    for left in range(minutes, -1, -1):
        try:
            return action(*args)
        except (requests.RequestException, SystemExit) as e:
            if not left or isinstance(e, SystemExit) and "Maximum" not in str(e):
                raise
            time.sleep(60)


def wait(stage):
    start, now = time.time(), "QUEUED"
    while now in ("QUEUED", "RUNNING", "NEW_SCRIPT"):
        time.sleep(60)
        now, why = patiently(state, stage)
    print(f"{time.strftime('%T')} {stage}: {now} after {(time.time() - start) / 60:.0f} min {why}", flush=True)
    if now != "COMPLETE":
        raise SystemExit(f"stopped at {stage}")


def after(*stages):
    """Wait for all but the last stage, then run the last one."""
    for stage in stages[:-1]:
        wait(stage)
    queue(stages[-1])


def queue(*stages):
    for stage in stages:
        patiently(run, stage, minutes=720)
        wait(stage)


def outputs(stage):
    request, files = about(api.ApiListKernelSessionOutputRequest(), stage), []
    while True:
        page = kernels().list_kernel_session_output(request)
        files += page.files or []
        if not page.next_page_token:
            return files, page.log or ""
        request.page_token = page.next_page_token


def live(stage, quiet=20):
    """The log of a stage that is still running. Kaggle repeats it from the start, then waits for more."""
    request, text = about(api.ApiGetKernelSessionLogsStreamRequest(), stage), []
    answer = kernels().get_kernel_session_logs_stream(request)
    answer.raw._fp.fp.raw._sock.settimeout(quiet)
    try:
        for line in answer.iter_lines():
            if line.startswith(b"data: {"):
                text.append(json.loads(line[6:])["data"])
    except requests.RequestException:  # nothing new for a while
        pass
    print("".join(text))


def log(stage):
    text = outputs(stage)[1]
    try:
        text = "".join(part["data"] for part in json.loads(text))
    except ValueError:
        pass
    print(text)


def fetch(stage, folder):
    for f in outputs(stage)[0]:
        target = Path(folder) / f.file_name
        target.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with requests.get(f.url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(target, "wb") as out:
                for part in r.iter_content(1 << 20):
                    out.write(part)
        print(f"{target} {target.stat().st_size / 1e6:.1f} MB in {time.time() - start:.0f}s")


if __name__ == "__main__":
    command, *rest = sys.argv[1:] or ["help"]
    todo = {"run": run, "status": status, "log": log, "live": live, "fetch": fetch, "queue": queue, "after": after}.get(command)
    if todo is None or not rest or rest[0] not in STAGES:
        raise SystemExit(__doc__ + "\nstages: " + ", ".join(STAGES))
    todo(*rest)
