import argparse
import io
import json
import tarfile
from pathlib import Path

import pytest
from rich.console import Console
from seesawml.utils.submit.arc_handler import WorkerSpec
from seesawml.utils.submit.arc_submit import _manage
from seesawml.utils.submit.arc_submitter import ArcSubmitter, JobSeries, SubmitSpec, read_printed_progress


def _stopped(saved):
    return {"state": "stopped", "step": saved, "saved": saved, "steps": 300}


_CANCELLED = "LRMS error: (15) Job was cancelled"
_BROKEN = f"{WorkerSpec.broken_line}: the GPUs of gwn09 do not work"
_HOLDING = f"{_BROKEN}\n{WorkerSpec.holding_line}\n"
_DONE = {"state": "done", "step": 300, "saved": 300, "steps": 300, "loss": 1.25}


class Site:
    """An ARC site in memory. `ends[n]` is how the n-th job ends: its ARC state and its progress files.

    `None` for the files is a job that left no results. A string is one that never started: `_BROKEN` is its output,
    any other is what the site says about it. With `_HOLDING` it waits on its broken node.
    """

    def __init__(self, ends):
        self.ends = ends
        self.sent = []
        self.states = {}
        self.cleaned = []
        self.killed = []
        self.refuses = set()

    def __call__(self, argv, timeout=300):
        return getattr(self, argv[0])(argv[1:])

    def arcsub(self, argv):
        xrsl = Path(argv[-1])
        if xrsl.stem in self.refuses:
            raise RuntimeError("arcsub exited 1: no")

        job_id = f"https://site/{len(self.sent) + 1}"
        with Path(argv[argv.index("-o") + 1]).open("a") as ids:
            ids.write(f"{job_id}\n")

        self.sent.append(xrsl.name)
        # what every look at the job finds
        self.states[job_id] = ["Queuing", "Running", self.ends[len(self.sent) - 1][0]]

        return f"Job submitted with jobid: {job_id}"

    def arcstat(self, argv):
        jobs = []
        warnings = ""
        for job_id in argv[argv.index("-j") + 2 :]:
            if job_id in self.killed:
                warnings += f"Warning: Job not found in job list: {job_id}\n"
                continue

            states = self.states[job_id]
            jobs.append({"id": job_id, "name": "job", "state": states.pop(0) if len(states) > 1 else states[0]})

        return warnings + json.dumps({"jobs": jobs}, indent=1)

    def arccat(self, argv):
        if self.ends[int(argv[-1].rsplit("/", 1)[-1]) - 1][1] == _HOLDING:
            return _HOLDING

        return 'starting\nPROGRESS a {"state": "running", "step": 50, "steps": 300, "seconds_left": 5400}\n'

    def arcget(self, argv):
        number = int(argv[-1].rsplit("/", 1)[-1])
        if argv[-1] in self.refuses:
            raise RuntimeError("arcget exited 1: no")

        job_dir = Path(argv[argv.index("-D") + 1]) / str(number)
        job_dir.mkdir()

        files = self.ends[number - 1][1]
        if files == _BROKEN:
            (job_dir / "run.out").write_text(files)
            return ""

        if isinstance(files, str):
            (job_dir / "arc").mkdir()
            (job_dir / "arc/failed").write_text(files)
            return ""

        (job_dir / "run.out").write_text(f"output of job {number}\n")
        if files is not None:
            with tarfile.open(job_dir / WorkerSpec().results_name, "w") as archive:
                folder = tarfile.TarInfo("output")
                folder.type, folder.mode = tarfile.DIRTYPE, 0o755
                archive.addfile(folder)
                archive.addfile(tarfile.TarInfo("compiled.tar.gz"))

                for name, values in files.items():
                    text = json.dumps(values).encode()
                    member = tarfile.TarInfo(f"output/logs/progress/{self.tag_of(number)}/{name}.json")
                    member.size = len(text)
                    archive.addfile(member, io.BytesIO(text))

        return ""

    def tag_of(self, number):
        return self.sent[number - 1].removesuffix(".xrsl").removesuffix("_continue")

    def arcclean(self, argv):
        self.cleaned.append(argv[-1])
        return ""

    def arckill(self, argv):
        self.killed.append(argv[-1])
        return ""


@pytest.fixture
def start(tmp_path, monkeypatch):
    """Build a submitter for a site, and the series that it sends there."""

    def build(*ends, tags=("a",), **values):
        site = Site(list(ends))
        monkeypatch.setattr(ArcSubmitter, "_run_arc", lambda self, argv, timeout=300: site(argv, timeout))
        submitter = ArcSubmitter(tmp_path, poll_interval=0)

        all_series = []
        for tag in tags:
            (tmp_path / tag / "batch").mkdir(parents=True)
            settings = {"walltime": 7200, "jobs": 12, "clusters": ["site"], **values}
            all_series.append(JobSeries(tag=tag, **settings))
            submitter.save(all_series[-1])

        return submitter, site, all_series

    return build


def test_a_training_continues_until_it_is_done(start, tmp_path):
    ends = [("Finished", {"a": _stopped(100)}), ("Finished", {"a": _stopped(200)}), ("Finished", {"a": _DONE})]
    submitter, site, (a,) = start(*ends)
    submitter.track([a])

    assert (a.state, a.job, a.submitted) == ("done", 3, 3)
    assert site.sent == ["a.xrsl", "a_continue.xrsl", "a_continue.xrsl"]
    assert site.cleaned == ["https://site/1", "https://site/2", "https://site/3"]
    # the last results are unpacked without the compiled code, and the output of every job is kept
    assert json.loads((tmp_path / "a/output/logs/progress/a/a.json").read_text()) == _DONE
    assert not (tmp_path / "a/compiled.tar.gz").exists()
    assert (tmp_path / "a/job_2/run.out").read_text() == "output of job 2\n"


def test_a_failed_job_logs_what_the_site_says(tmp_path):
    submitter = ArcSubmitter(tmp_path)
    (tmp_path / "arc").mkdir()
    (tmp_path / "arc/failed").write_text("LRMS error: (15) Job was cancelled\n")
    assert submitter._reason(tmp_path) == "The site says: LRMS error: (15) Job was cancelled. It left no output."

    (tmp_path / "run.out").write_text('starting\nPROGRESS a {"step": 50}\nout of memory\n')
    assert submitter._reason(tmp_path).endswith("cancelled. Its last lines:\nstarting\nout of memory")


def test_a_job_without_results_is_sent_again(start):
    ends = [("Finished", {"a": _stopped(100)}), ("Failed", None), ("Failed", None), ("Finished", {"a": _DONE})]
    submitter, site, (a,) = start(*ends)
    submitter.track([a])

    # it does not count towards the hours, and it continues from the results before it
    assert (a.state, a.job, a.submitted) == ("done", 2, 4)
    assert site.sent[1:] == ["a_continue.xrsl"] * 3


def test_a_job_that_could_not_be_fetched_stays_on_the_site(start):
    submitter, site, (a,) = start(("Failed", {"a": _stopped(100)}), ("Finished", {"a": _DONE}))
    site.refuses.add("https://site/1")
    submitter.track([a])

    assert (a.state, a.submitted) == ("done", 2)
    assert site.cleaned == ["https://site/2"]


def test_results_that_cannot_be_unpacked_do_not_stop_the_other_series(start, tmp_path):
    submitter, _, (a,) = start()
    (tmp_path / "a/results.tar").write_text("no archive")
    submitter.close(a, "out of time")

    assert a.state == "out of time"


@pytest.mark.parametrize("end", [_CANCELLED, _BROKEN])
def test_a_broken_node_does_not_end_a_series(start, end):
    submitter, site, (a,) = start(*[("Failed", end)] * 5, ("Finished", {"a": _DONE}))
    for _ in range(9):
        submitter.update([a])

    # it waits before it sends the same job again
    assert (a.state, a.tries, len(site.sent)) == ("waiting", 0, 1)

    a.send_after = 0.0
    submitter.submit_spec = SubmitSpec(retry_seconds=0)
    submitter.track([a])
    assert (a.state, a.job, len(site.sent)) == ("done", 1, 6)


@pytest.mark.parametrize("by_hand", [False, True])
def test_a_job_on_a_broken_node_makes_way_for_the_next_one(start, tmp_path, by_hand):
    submitter, site, (a,) = start(("Running", _HOLDING), ("Finished", {"a": _DONE}))
    for _ in range(3):
        submitter.update([a])

    # the next one is sent at once, and the first one stays until it has kept that away from its node
    assert (a.state, a.job, a.held, len(site.sent)) == ("submitted", 1, ["https://site/1"], 2)
    assert _BROKEN in (tmp_path / "a/job_1/run.out").read_text()
    submitter.update([a])
    assert a.held == ["https://site/1"]

    site.states["https://site/1"] = ["Failed"]
    if by_hand:
        site.arckill(["arckill", "-j", "jobs.joblist", "https://site/1"])

    submitter.track([a])
    assert (a.state, a.held, len(site.sent)) == ("done", [], 2)
    # nothing stays on the site, and one that was ended by hand is not there any more
    assert ("https://site/1" in site.cleaned) is not by_hand


def test_it_waits_after_several_broken_nodes_in_a_row(start):
    submitter, site, (a,) = start(*[("Running", _HOLDING)] * 5, ("Finished", {"a": _DONE}))
    for _ in range(20):
        submitter.update([a])

    # then it is more likely the image than the nodes
    assert (a.state, a.tries, len(site.sent)) == ("waiting", 0, 3)

    submitter.submit_spec = SubmitSpec(retry_seconds=0)
    a.send_after = 0.0
    submitter.track([a])
    assert (a.state, a.broken, len(site.sent)) == ("done", 0, 6)


def test_kill_also_ends_the_job_on_a_broken_node(start, monkeypatch):
    submitter, site, (a,) = start(("Running", _HOLDING), ("Finished", {"a": _DONE}))
    for _ in range(3):
        submitter.update([a])

    def refuses_the_second(argv):
        if argv[-1] == "https://site/2":
            raise RuntimeError("arckill exited 1: no")

        site.killed.append(argv[-1])

    # one that cannot be ended does not keep the others alive
    with monkeypatch.context() as context:
        context.setattr(site, "arckill", refuses_the_second)
        with pytest.raises(RuntimeError, match="arckill exited 1: no"):
            submitter.kill(a)

    assert site.killed == ["https://site/1"]

    site.killed.clear()
    submitter.kill(a)
    assert (a.state, a.held, site.killed) == ("killed", [], ["https://site/2", "https://site/1"])


@pytest.mark.parametrize(
    "end",
    [
        ("Failed", None),
        ("Finished", {"a": _stopped(0)}),
        ("Failed", {"a": _stopped(0)}),
        ("Failed", "Failed in files download (pre-processing)"),
    ],
)
def test_it_gives_up_without_progress(start, end):
    submitter, site, (a,) = start(*[end] * 4)

    with pytest.raises(RuntimeError, match=r"Failed: a\."):
        submitter.track([a])

    assert (a.state, len(site.sent)) == ("failed", 3)


def test_it_stops_when_the_hours_are_used_up_and_goes_on_with_more(start):
    ends = [("Finished", {"a": _stopped(saved)}) for saved in (100, 200)] + [("Finished", {"a": _DONE})]
    submitter, site, (a,) = start(*ends, jobs=2)
    submitter.track([a])

    assert (a.state, len(site.sent)) == ("out of time", 2)
    (a,) = submitter.load(["a"])
    with pytest.raises(ValueError, match="--total"):
        submitter.reopen(a, None)

    (a,) = submitter.load(["a"])
    submitter.reopen(a, 5 * 3600)
    submitter.track([a])

    assert (a.state, a.job, a.jobs) == ("done", 3, 3)


def test_a_command_without_progress_is_done_when_it_ends_well(start):
    submitter, _, (a,) = start(("Finished", {}), jobs=1)
    submitter.track([a])

    assert a.state == "done"


def test_a_failed_step_does_not_stop_the_others_of_its_chain(start):
    failed = {"state": "failed"}
    ends = [
        ("Failed", {"x": failed, "y": _stopped(100)}),
        ("Failed", {"x": failed, "y": _DONE}),
        *[("Failed", {"x": failed, "y": _DONE})] * 3,
    ]
    submitter, site, (a,) = start(*ends, steps=["x", "y"])

    with pytest.raises(RuntimeError, match="Failed: a"):
        submitter.track([a])

    # two jobs with progress, then three attempts at the step that always fails
    assert len(site.sent) == 5


def test_another_process_goes_on_from_the_files(start, tmp_path):
    submitter, site, (a,) = start(("Finished", {"a": _stopped(100)}), ("Finished", {"a": _DONE}))
    submitter.submit(a)
    assert a.state == "submitted"

    # the first process ended after arcsub wrote the id and before it could save the state
    a.submitted, a.job_id, a.state = 0, "", "waiting"
    submitter.save(a)

    other = ArcSubmitter(tmp_path, poll_interval=0)
    (a,) = other.load([])
    other.track([a])

    assert (a.state, len(site.sent)) == ("done", 2)


def test_only_one_process_sends_the_jobs_of_a_series(start, tmp_path):
    submitter, _, (a,) = start()

    assert submitter.lock(a)
    assert not ArcSubmitter(tmp_path).lock(a)


def test_another_process_can_take_a_series_that_has_ended(start, tmp_path):
    submitter, _, (a, b) = start(("Finished", {"a": _DONE}), tags=("a", "b"))
    assert submitter.lock(a) and submitter.lock(b)
    for _ in range(4):
        submitter.update([a])

    assert a.state == "done"
    other = ArcSubmitter(tmp_path)
    assert other.lock(a)
    assert not other.lock(b)


def test_clean_deletes_only_what_has_ended(start, tmp_path):
    submitter, _, (a, b) = start(("Finished", {"a": _stopped(100)}), tags=("a", "b"))
    submitter.update([a])
    submitter.close(b, "failed")

    _manage(submitter, argparse.Namespace(subcommand="clean", overrides=["a", "b"]))

    assert (tmp_path / "a/state.json").exists()
    assert not (tmp_path / "b").exists()


def test_one_training_that_cannot_be_sent_does_not_hold_up_the_others(start):
    submitter, site, (a, b) = start(("Finished", {"b": _DONE}), tags=("a", "b"))
    site.refuses = {"a"}
    for _ in range(4):
        submitter.update([a, b])

    assert (a.state, b.state) == ("waiting", "done")


def test_kill_ends_the_job_and_the_process_that_tracks_it(start, tmp_path):
    submitter, site, (a,) = start(*[("Finished", {"a": _stopped(100)})] * 2)
    submitter.update([a])

    other = ArcSubmitter(tmp_path)
    other.kill(other.load(["a"])[0])
    submitter.track([a])

    assert (a.state, len(site.sent)) == ("killed", 1)
    assert site.killed[0] == "https://site/1"
    (loaded,) = other.load(["a"])
    assert (loaded.state, loaded.job_id) == ("killed", "")

    # `arc track a` takes it up again
    other.reopen(a, None)
    other.update([a])

    assert (a.state, site.sent) == ("submitted", ["a.xrsl"] * 2)


def test_a_job_that_could_not_be_killed_can_be_killed_again(start, monkeypatch):
    submitter, site, (a,) = start(("Finished", {"a": _DONE}))
    submitter.submit(a)

    with monkeypatch.context() as context:
        context.setattr(site, "arckill", lambda argv: (_ for _ in ()).throw(RuntimeError("arckill exited 1: no")))
        with pytest.raises(RuntimeError, match="arckill"):
            submitter.kill(a)

        # the process that tracks it keeps the job as well
        submitter.update([a])

    (a,) = submitter.load(["a"])
    assert (a.is_open, a.job_id) == (True, "https://site/1")
    submitter.update([a])

    assert (a.state, site.killed) == ("killed", ["https://site/1"])


def test_a_job_without_a_state_is_not_sent_again_but_can_be_killed(start, monkeypatch):
    submitter, site, (a,) = start(("Finished", {"a": _DONE}))
    submitter.submit(a)

    # `arcstat` lists nothing when it cannot reach the site, and also when the site has forgotten the job
    monkeypatch.setattr(site, "arcstat", lambda argv: '{"jobs": []}')
    submitter.update([a])
    assert (a.state, len(site.sent)) == ("submitted", 1)

    def forgotten(argv):
        raise RuntimeError("arckill exited 1: WARNING: Failed to process job: 1 - 404 Job not found")

    monkeypatch.setattr(site, "arckill", forgotten)
    submitter.kill(a)
    assert a.state == "killed"


def test_unknown_tags_raise(start):
    submitter, _, _ = start()

    with pytest.raises(ValueError, match="no jobs with the tag 'b'"):
        submitter.load(["b"])


def _text(table):
    console = Console(width=120, no_color=True, record=True, file=io.StringIO())
    console.print(table)

    return console.export_text()


def test_the_table_shows_every_step_of_a_chain(start):
    submitter, _, (a, b) = start(*[("Finished", {"b": _DONE})] * 2, tags=("a", "b"))
    b.steps = ["x", "y"]
    b.progress = {"x": _DONE}

    for _ in range(3):
        submitter.update([a])

    rows = [line.split() for line in _text(submitter.table([a, b])).splitlines()]
    assert ["a", "1/12", "running", "0:00", "50/300", "16%", "1.5", "h"] in rows
    assert ["x", "done", "300/300", "100%", "1.2500"] in rows
    assert ["y", "waiting"] in rows


def test_the_last_whole_progress_line_counts():
    lines = ['PROGRESS a {"state": "running"}', 'step 7/30 PROGRESS a {"state": "stopped"}', 'PROGRESS a {"sta']

    assert read_printed_progress("\n".join(lines), "PROGRESS") == {"a": {"state": "stopped"}}


@pytest.mark.parametrize(("left", "error"), [("0\n", RuntimeError), ("100\n", None)])
def test_a_proxy_that_has_ended_raises(start, monkeypatch, left, error):
    submitter, _, _ = start()
    monkeypatch.setattr(submitter, "_run_arc", lambda argv: left)

    if error is None:
        submitter.check_proxy(3600)
    else:
        with pytest.raises(error, match="proxy"):
            submitter.check_proxy(3600)
