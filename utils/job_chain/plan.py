"""
Planning under the pool: which studies it runs (prepare, and the campaign queue's later entries), their phase
plans and the transitions between them (advance), and a trial's launch config (launch). All of it goes through
campaign_runner's own planning and config helpers, over the studies' own artifacts, so a chained study plans
the same phases, picks and trial configs as one run by `python -m campaign_runner` -- and a chain picks up where an
earlier chain left off: a trial complete on disk is never run again, anything else is run or resumed. The two
runners do not share studies: one started by either is refused by the other (campaign_runner._study_metadata).

What differs is who plans. Every worker comes by here between its trials (worker.Worker._work), and whatever is due
is done by ONE of them at a time, under the pool's plan lock, and published in queue.json -- from which every
worker takes it, never deriving a plan of its own. What can be due (advance):

  - A started study's yaml (config/campaigns/CAMP/STUDY.yaml) reads differently from the read in force. It is
    edited while it runs as under campaign_runner, which re-reads it before every trial: the new read is validated
    -- every arm x coord's config constructed, on that worker's allocation -- and taken up, or reported and set
    aside until the file changes again (a file caught mid-edit never takes the chain down: the last good read
    stays in force). Taken up, it makes every published plan of the study stale. A read that switches the
    study off (`active: false`) names no phase at all (_phases): its published phases are seen out like any
    phase an edit switches off -- nobody claims a trial of them any more, those in an owner's hands run to their
    release, the tree is left as it is -- and a read that switches it back on has them planned again, over what
    is on disk.
  - A phase is to be published (its study's phases before it are complete: the dependency campaign_runner
    enforces -- refine picks need every screening trial, trainval stops every refine trial), planned again (its
    plan is stale: the yaml changed, or an earlier phase was planned again and its results are in), or closed out
    (its trials have all ended: its tables re-rendered from disk over everything that is in, as the runner does
    at a phase's end). A plan is applied to the tree (_apply) and every trial's control dir is created before it
    is published, so a planner that dies anywhere is simply redone by the next.
  - The queue's next study is to be started (_start_next): config/campaign_queue.yaml and the queued campaigns'
    config dirs are read as they are now (campaign_runner._queue_entries), so entries can be added while the chain
    runs -- a campaign queued, a study's yaml added to a queued campaign's dir, a study switched on --
    and the first one not started yet is started once nothing of the
    started studies is left for a session to take -- an earlier study's work always goes first (queue.View),
    a later one only fills what would be idle time.

A plan that changes under running trials (_replan). Trials the new plan drops -- an arm, coord, dataset or seed taken
out of the yaml, a refine pick superseded by a new screening best -- are marked first, so nobody claims one any
more, and the new plan waits, the old one in force, until none of them is in an owner's hands: their dirs are
about to be deleted, and campaign_runner too finishes its running trial before it applies an edit (a dropped
trial's render it kills rather than waits out: campaign_runner._reconcile_render). What a plan adds needs no such
wait. A phase planned again is reopened, and the phases after it are held until it is complete again and they have
been planned again over its results -- as an edit under campaign_runner sends a study back to its screening phase.

    queue.json    {"rev", "rejected", "studies": [{"campaign", "study", "text", "rejected", "phases":
                  {phase: None | {"plan", "trials", "final", "stale"}}}]}
                  studies: those started, in that order. text: the study's yaml as last read and taken up;
                  rejected: the read set aside as invalid since, if any. phases: the study's phases in order;
                  None until published. plan: the phase's _Plan; trials: its (dataset, arm, coord, n) in launch
                  order, n the seed's 1-based index in plan's seeds (queue.Trial); final: None | 'complete' |
                  'incomplete'; stale: None | 'replan' | 'dropping' (queue.View). rev: moved on whenever a plan is
                  replaced (queue.view). rejected (top level): the queue entry found unstartable, with its
                  campaign's config dir as it then read (_read_camp)
"""

from functools import lru_cache
from typing import NamedTuple
import yaml

import campaign_runner as cr
from utils import chkpt
from utils.config import StudyConfig, eval_regimes, field_kwargs
from utils.log import PrintLog
from utils.job_chain import queue
from utils.job_chain.queue import Trial
from utils.job_chain.store import LockTimeout, Pool, flock, pool_root
from utils.train import report_lock
from utils.utils import load_json, save_json


# what a study's yaml, or a study's start, fails with when it is not (yet) one to run: a file mid-edit, an
# invalid field, a duplicate name, a bad or inert override, a study that is not a chain's to take
_INVALID = (SystemExit, yaml.YAMLError, TypeError, ValueError)


def prepare(pool_id: str, camp_name: str, study_name: str, budget: int, job: str) -> Pool:
    """Create the pool `pool_id` and start its first study, config/campaigns/CAMP/STUDY.yaml -- the campaign queue's
    first entry (_kickoff); the queue's later entries are started by the workers, as they get to them
    (_start_next). Nothing is planned and no trial dir is touched here; the workers do that. A study that can't
    be started raises, and no pool is made. `job`: the Slurm job this is done in -- the chain's first session
    (store.Pool.create)."""
    dpath_root = pool_root(cr.paths["root"])
    dpath_root.mkdir(parents=True, exist_ok=True)
    pool = Pool(dpath_root / pool_id)
    pool.create([_kickoff(camp_name, study_name, _read_text(camp_name, study_name), clear=True)], budget, job)
    return pool

def _read_text(camp_name: str, study_name: str) -> str | None:
    """config/campaigns/CAMP/STUDY.yaml as it reads now: '' when there is no such file (an invalid read), None when it
    can't be read just now (unknown: looked at again at the next pass)."""
    try:
        return cr._fpath_study_yaml(camp_name, study_name).read_text()
    except FileNotFoundError:
        return ""
    except OSError:
        return None

def _read_camp(camp_name: str) -> str | None:
    """Every yaml under config/campaigns/CAMP/ as it reads now, as one string: what starting a study is decided on
    -- its own yaml, and at its campaign's first launch its sibling studies' (validated with it:
    campaign_runner._validate_campaign) and the campaign's baseline overrides. '' with no such dir, None when it
    can't be read just now (unknown: looked at again at the next pass)."""
    try:
        return "".join(f"{fpath.name}\n{fpath.read_text()}\n"
                       for fpath in sorted((cr.paths["config"] / "campaigns" / camp_name).glob("*.yaml")))
    except OSError:
        return None

@lru_cache(maxsize=None)
def _defn(text: str, camp_name: str, study_name: str) -> tuple:
    """(StudyConfig, arms, coords, cfg_snapshot) of a started study under one read of its yaml (`text`): the read
    expanded over the study's frozen config snapshot (frozen at its kickoff), whose frozen group never changes --
    its live params are brought up to date, in place, at every trial's launch (launch)."""
    cfg_snapshot = cr._load_snapshot(cr._fpath_study_config(camp_name, study_name))
    cfg = StudyConfig(**field_kwargs(yaml.safe_load(text)), aliases=cfg_snapshot["aliases"])
    arms, coords = cr._expand_matrix(cfg.ablation_arms, cfg.hpo_coords, cfg_snapshot["aliases"], cfg.baseline_overrides)
    return cfg, arms, coords, cfg_snapshot

def _phases(cfg: StudyConfig) -> list[str]:
    """The phases a read of a study's yaml names, in order: none when it switches the study off
    (`active: false`)."""
    if not cfg.active:
        return []
    return ["screen"] + (["refine"] if cfg.n_trials_refine is not None else []) + (["trainval"] if cfg.trainval else [])

def _check(camp_name: str, study_name: str, text: str) -> None:
    """Validate a read of a started study's yaml as campaign_runner validates one (_Study.read): it parses, its
    matrix expands, and every arm x coord's effective config is constructed for every dataset -- on THIS session's
    allocation: a session the chain runs on a different number of GPUs (`allow-mixed-gpus` on) is not
    checked for. Raises (_INVALID)."""
    cfg, arms, coords, cfg_snapshot = _defn(text, camp_name, study_name)
    cr._Study(camp_name, study_name, cfg_snapshot)._check(cfg, arms, coords)

def _kickoff(camp_name: str, study_name: str, text: str, clear: bool) -> dict:
    """Start a study as a launch of campaign_runner does (_study_steps, up to its first phase), from `text`, its
    yaml as read. Everything is validated before anything is written: the matrix; the campaign's commit and its
    GPUs (campaign_runner._check_gpus: this session's have to be the type and count the campaign runs on, unless
    `allow-mixed-gpus` is on); its
    campaign's config snapshot and its own (loaded where frozen, built where not: the campaign's under the study's
    baseline-overrides, as `text` reads) -- which have to be ones a chain can run; at the campaign's first launch
    every study of it that is switched on (campaign_runner._validate_campaign); and every arm x coord's effective
    config of this one, constructed for every dataset. Only then are study_metadata.json and its campaign's
    camp_metadata.json written (a study that campaign_runner started is refused there) -- so a study refused before
    that is still campaign_runner's to take -- the two snapshots frozen where they are not yet, and base_eval_cache/
    cleared for a new campaign whose snapshot says so (`clear` off: left as it is, because trials of the chain's
    other campaigns are running, and read it). Raises (_INVALID) for a study that can't be started. Returns the
    study's queue.json entry."""
    cfg = StudyConfig(**field_kwargs(yaml.safe_load(text)), aliases=cr._camp_aliases(camp_name))
    cr._expand_matrix(cfg.ablation_arms, cfg.hpo_coords, baseline_overrides=cfg.baseline_overrides)
    cr._check_commit(camp_name)  # before anything of the study is written: a campaign is not resumed under another commit
    cr._check_gpus(camp_name)  # ...nor on another GPU type or count
    new_campaign = not (cr._dpath_campaign(camp_name) / "camp_metadata.json").exists()
    fpath_camp = cr._fpath_camp_config(camp_name)
    cfg_camp = cr._load_or_build_campaign_config(camp_name)
    cfg_snapshot = cr._load_or_build_study_config(camp_name, study_name, cfg_camp, cfg.baseline_overrides)
    if cfg_snapshot["train"]["operational"]["del-base-eval-cache"] == "trial":
        raise SystemExit(f"study '{camp_name}/{study_name}' runs under operational.del-base-eval-cache: trial, which a job chain "
                         f"can't honor -- its concurrent trials share base_eval_cache/. Run it with python -m campaign_runner.")
    if not fpath_camp.exists():
        cr._validate_campaign(camp_name, cfg_camp)
    arms, coords = cr._expand_matrix(cfg.ablation_arms, cfg.hpo_coords, cfg_snapshot["aliases"], cfg.baseline_overrides)
    cr._Study(camp_name, study_name, cfg_snapshot)._check(cfg, arms, coords)
    cr._study_metadata(camp_name, study_name, "job_chain_runner")
    cr._freeze_snapshot(cfg_camp, fpath_camp)
    cr._freeze_snapshot(cfg_snapshot, cr._fpath_study_config(camp_name, study_name))
    if new_campaign and cfg_camp["train"]["operational"]["del-base-eval-cache"] == "campaign":
        if clear:
            cr._del_base_eval_cache()
        else:
            print(f"job_chain: '{camp_name}': base_eval_cache/ is not cleared (del-base-eval-cache: campaign) -- trials of "
                  f"the chain's other campaigns are running, and read it", flush=True)
    return {"campaign": camp_name, "study": study_name, "text": text, "rejected": None,
            "phases": {phase: None for phase in _phases(cfg)}}

def _plan(published: dict) -> cr._Plan:
    plan = published["plan"]
    stops = plan["chkpt_stops"]
    return cr._Plan([tuple(arm) for arm in plan["arms"]], [tuple(coord) for coord in plan["coords"]], plan["datasets"],
                    plan["seeds"], plan["matrix"], None if stops is None else {tuple(key): idx for *key, idx in stops})

def _entry(q: dict, camp_name: str, study_name: str) -> dict:
    """A started study's queue.json entry."""
    return next(e for e in q["studies"] if (e["campaign"], e["study"]) == (camp_name, study_name))

def write_manifest(pool: Pool, camp_name: str, study_name: str, phase: str, published: dict | None = None) -> None:
    """Rewrite the phase's phase_manifest.log over its published plan (`published`; default: as queue.json has it now --
    nothing, if the phase is planned no longer), its In Progress bucket the trials some worker owns right now -- and
    with it the summary manifests (study_manifest.log, camp_manifest.log) of every campaign the pool has started a
    study of, as their studies' yamls read now (campaign_runner._write_manifests)."""
    if published is None:
        published = _entry(load_json(pool.fpath_queue), camp_name, study_name)["phases"].get(phase)
        if published is None:
            return
    seeds = published["plan"]["seeds"]
    trials = [(dataset, arm, coord, seeds[n - 1]) for dataset, arm, coord, n in published["trials"]]
    owned = [trial for trial, listed in zip(trials, published["trials"])
             if (state := queue.read_state(pool, Trial(camp_name, study_name, phase, *listed))) is not None
             and state["status"] == "owned"]
    PrintLog.manifest(cr._dpath_phase(camp_name, study_name, phase), trials, seeds, in_progress=owned)
    cr._write_manifests(entry["campaign"] for entry in load_json(pool.fpath_queue)["studies"])

def advance(pool: Pool, view: queue.View) -> bool:
    """Do the planning that is due (module docstring), one planner at a time pool-wide: the plan lock is tried once,
    and a worker that doesn't get it leaves the planning to the one that has it -- claiming and training never wait
    on it. Everything is re-read under the lock, and every step is published to queue.json as soon as it is made.
    Returns whether this call made any."""
    q = load_json(pool.fpath_queue)
    if not (view.due() or _edited(q) or _to_start(q, view) is not None):
        return False
    try:
        with flock(pool.dpath / ".plan.lock", timeout=0):
            made = False
            while True:
                q = load_json(pool.fpath_queue)
                if not (_take_up(q) or _transition(pool, q) or _start_next(pool, q)):
                    return made
                save_json(q, pool.fpath_queue)
                made = True
    except LockTimeout:
        return False

def _edited(q: dict) -> bool:
    """Whether a started study's yaml reads differently from the read in force, and from the one last set aside."""
    return any((text := _read_text(entry["campaign"], entry["study"])) is not None
               and text not in (entry["text"], entry["rejected"]) for entry in q["studies"])

def _take_up(q: dict) -> bool:
    """Take up the first started study's yaml that reads differently from the read in force (_edited): validated
    (_check), it becomes the read in force -- the study's phases those it names (one it switches on waits its
    turn to be published; one it switches off stays until _replan has seen its trials out), every published plan
    stale -- or it is reported and set aside until the file changes again. Returns whether queue.json changed."""
    for entry in q["studies"]:
        camp_name, study_name = entry["campaign"], entry["study"]
        text = _read_text(camp_name, study_name)
        if text is None or text in (entry["text"], entry["rejected"]):
            continue
        try:
            _check(camp_name, study_name, text)
        except _INVALID as e:
            entry["rejected"] = text
            print(f"job_chain: study '{camp_name}/{study_name}': config invalid -- keeping the last good read until it "
                  f"is fixed: {e}", flush=True)
            return True
        named, published = _phases(_defn(text, camp_name, study_name)[0]), entry["phases"]
        entry.update(text=text, rejected=None, phases={phase: published.get(phase) for phase in cr._PHASES
                                                        if phase in named or published.get(phase) is not None})
        for record in entry["phases"].values():
            if record is not None:
                record["stale"] = "replan"
        print(f"job_chain: study '{camp_name}/{study_name}': edit taken up", flush=True)
        return True
    return False

def _transition(pool: Pool, q: dict) -> bool:
    """Make the first phase transition that is due (queue.View.due) and can be made now. Returns whether one was."""
    view = queue.view(pool)
    for idx, phase, what in view.due():
        entry = q["studies"][idx]
        if what == "finalize":
            entry["phases"][phase]["final"] = _finalize(pool, entry, phase, view)
        elif what == "publish":
            entry["phases"][phase] = _publish(pool, entry, phase)
        elif not _replan(pool, q, entry, phase):
            continue  # its new plan is waiting on trials it drops: nothing changed
        return True
    return False

def _derive(entry: dict, phase: str) -> cr._Plan:
    """The phase's plan under the study's yaml as read and the earlier phases' results as they are on disk."""
    camp_name, study_name = entry["campaign"], entry["study"]
    cfg, arms, coords, _ = _defn(entry["text"], camp_name, study_name)
    plans = cr._plan_phases(camp_name, study_name, phase, cfg, arms, coords)
    if plans is None:
        raise RuntimeError(f"'{camp_name}/{study_name}' {phase} is due, but a trial of an earlier phase is not complete on disk")
    return plans[-1]

def _publish(pool: Pool, entry: dict, phase: str) -> dict:
    """Plan a phase for the first time under this pool, as campaign_runner._run_phase does at a phase's entry: the
    plan applied (_apply) -- less the phase clock, which each session starts for itself as it launches a trial of
    the phase (worker.Worker._clock_in). Returns the phase's queue.json record; the caller publishes it, and until
    then no worker knows of these trials."""
    dpath_phase = cr._dpath_phase(entry["campaign"], entry["study"], phase)
    dpath_phase.mkdir(parents=True, exist_ok=True)
    return _apply(pool, entry, phase, _derive(entry, phase))

def _apply(pool: Pool, entry: dict, phase: str, plan: cr._Plan) -> dict:
    """Bring the phase's tree in line with `plan` as campaign_runner does (_apply_plan -- under the phase's
    report lock: trials of the phase may be finishing on other workers, and their end-of-trial aggregation reads
    the matrix this rewrites and the dirs it prunes), then create every planned trial's control dir -- complete
    already where the trial is (run before the pool had the study, or a refine pick's copied screening trials)
    and its post-trial render with it (one whose render was cut off is left to be claimed: whoever takes it runs
    the render), and on record at the checkpoint an earlier chain left it with, so that taking it up there is not
    progress. Returns the phase's queue.json record."""
    camp_name, study_name = entry["campaign"], entry["study"]
    dpath_phase = cr._dpath_phase(camp_name, study_name, phase)
    with report_lock(dpath_phase):
        cr._apply_plan(camp_name, study_name, phase, _defn(entry["text"], camp_name, study_name)[3], plan)
    listed = []
    for dataset, arm, coord, seed in plan.trials():
        dpath_trial = cr._dpath_trial(dpath_phase, dataset, arm, coord, seed)
        complete = cr._check_trial_completion(dpath_trial)
        if complete:
            cr._remove_chkpts(dpath_trial)  # still there if whoever completed it never got to them
        listed.append([dataset, arm, coord, plan.seeds.index(seed) + 1])
        queue.init_trial(pool, Trial(camp_name, study_name, phase, *listed[-1]), complete and not cr._render_owed(dpath_trial),
                         started=dpath_trial.exists(), progress=chkpt.progress(dpath_trial / "chkpts/in_progress"))
    stops = None if plan.chkpt_stops is None else [[*key, idx] for key, idx in plan.chkpt_stops.items()]
    return {"plan": {"arms": plan.arms, "coords": plan.coords, "datasets": plan.datasets, "seeds": plan.seeds,
                     "matrix": plan.matrix, "chkpt_stops": stops},
            "trials": listed, "final": None, "stale": None}

def _replan(pool: Pool, q: dict, entry: dict, phase: str) -> bool:
    """Derive a published phase's plan again -- its study's yaml, or an earlier phase's results, changed since it
    was planned -- and bring the phase in line with it (module docstring). The trials the new plan drops are marked
    (queue.mark), and while one of them is in an owner's hands the rest waits ('dropping'). After that: a plan that
    comes out as it was is current again as it stands; a changed one is applied (_apply: what it drops pruned, what
    it adds recorded), the phase reopened, and the study's later phases made stale -- their plans follow from this
    one's results; a phase the yaml has switched off is planned no longer, its tree left as it is (as a study
    run by campaign_runner leaves it). Returns whether queue.json changed."""
    camp_name, study_name, published = entry["campaign"], entry["study"], entry["phases"][phase]
    plan = _derive(entry, phase) if phase in _phases(_defn(entry["text"], camp_name, study_name)[0]) else None
    kept = set() if plan is None else {(dataset, arm, coord, plan.seeds.index(seed) + 1) for dataset, arm, coord, seed in plan.trials()}
    waiting = False
    for listed in published["trials"]:
        state = queue.mark(pool, Trial(camp_name, study_name, phase, *listed), dropped=tuple(listed) not in kept)
        waiting |= tuple(listed) not in kept and (state is None or state["status"] == "owned")
    if waiting:
        changed = published["stale"] != "dropping"
        published["stale"] = "dropping"
        return changed
    if plan is not None and _plan(published) == plan:
        published["stale"] = None
        return True
    if plan is None:
        del entry["phases"][phase]
    else:
        entry["phases"][phase] = _apply(pool, entry, phase, plan)
        write_manifest(pool, camp_name, study_name, phase, entry["phases"][phase])
        for later in cr._PHASES[cr._PHASES.index(phase) + 1:]:
            if entry["phases"].get(later) is not None:
                entry["phases"][later]["stale"] = "replan"
    q["rev"] += 1
    return True

def _finalize(pool: Pool, entry: dict, phase: str, view: queue.View) -> str:
    """Close out a phase whose trials have all ended (per `view`, the reading that made this due): re-render its
    cross-coord tables and workbooks from disk (under the phase's report lock, like every other writer of them)
    and its manifest. 'complete', or 'incomplete' when a trial failed for good -- the study's later phases are
    then never published."""
    camp_name, study_name, published = entry["campaign"], entry["study"], entry["phases"][phase]
    cfg_snapshot = _defn(entry["text"], camp_name, study_name)[3]
    dpath_phase = cr._dpath_phase(camp_name, study_name, phase)
    with report_lock(dpath_phase):
        cr._render_phase_tables(camp_name, study_name, phase, eval_regimes(cfg_snapshot["reporting"]))
    write_manifest(pool, camp_name, study_name, phase, published)
    states = [state for trial, state in view.trials if trial[:3] == (camp_name, study_name, phase)]
    return "complete" if all(state["status"] == "complete" for state in states) else "incomplete"

def _next_entry(q: dict) -> tuple[str, str | None, str, set] | None:
    """(campaign, study, the study's yaml as it reads now, the started studies behind it in the queue) for the first
    entry the campaign queue calls for, as it reads now (campaign_runner._queue_entries: studies switched off are not
    entries), that the pool has not started -- (campaign, None, '', ...) for a queued campaign with no config dir. None
    when there is none, when the queue or that yaml can't be read just now (looked at again at the next pass), and
    when the entry is the one already found unstartable, its campaign's config dir reading as it did then
    (q['rejected'])."""
    try:
        entries = cr._queue_entries()
    except (OSError, yaml.YAMLError, TypeError, KeyError):
        return None
    started = {(entry["campaign"], entry["study"]) for entry in q["studies"]}
    for i, (camp_name, study_name) in enumerate(entries):
        if (camp_name, study_name) not in started:
            text, seen = "" if study_name is None else _read_text(camp_name, study_name), _read_camp(camp_name)
            if text is None or seen is None or [camp_name, study_name, seen] == q["rejected"]:
                return None
            # behind it: the started studies the queue first names after it (one named again further down -- a
            # campaign queued twice -- is where its first naming puts it)
            return camp_name, study_name, text, started & (set(entries[i + 1:]) - set(entries[:i]))
    return None

def _to_start(q: dict, view: queue.View) -> tuple | None:
    """The campaign queue's next entry (_next_entry), if it is to be started now: nothing of the started studies is
    left for a session to take -- or it comes before, in the queue's order, a started study that still has trials to
    run. That second case is a study switched on, or added to a campaign's dir, ahead of the one under way: it is
    started at once and put in front of it (_start_next), so the next new trial goes to the earliest study in the
    queue with one to run, as under campaign_runner."""
    nxt = _next_entry(q)
    if nxt is None:
        return None
    unfinished = {trial[:2] for trial, state in view.trials if state is None or state["status"] in ("available", "owned")}
    return nxt if not view.claimable() or nxt[3] & unfinished else None

def _start_next(pool: Pool, q: dict) -> bool:
    """Start the campaign queue's next entry (_to_start) once nothing of the started studies is left for a
    session to take: they are done, or what remains of them is in other sessions' hands or waiting on those (a
    phase's last trials, which its next phase can't be planned before). So studies run in queue order as under
    campaign_runner, except that a session with nothing to do in the earlier ones goes on to the next instead of
    sitting idle -- and comes back as soon as an earlier one has work again (queue.View.claimable's order). An
    entry ahead of a started study that still has trials to run doesn't wait for that: it is started at once, and
    takes its place in front of that study in queue.json -- the order trials are claimed in. An
    entry that can't be started is reported and left until its campaign's config dir reads differently (its own
    yaml, a sibling study's that a campaign's first launch validates with it, the campaign's baseline overrides);
    nothing behind it is started meanwhile. Returns whether queue.json changed."""
    view = queue.view(pool)
    if (nxt := _to_start(q, view)) is None:
        return False
    camp_name, study_name, text, behind = nxt
    seen = _read_camp(camp_name)  # before the kickoff reads it: an edit saved while that validates is not missed
    try:
        cr._load_study_config(camp_name, study_name)
        entry = _kickoff(camp_name, study_name, text, clear=not view.owned())
    except _INVALID as e:
        q["rejected"] = [camp_name, study_name, seen]
        print(f"job_chain: campaign queue entry '{cr._entry_name(camp_name, study_name)}' can't be started -- left until it "
              f"reads differently: {e}", flush=True)
        return True
    started = [(e["campaign"], e["study"]) for e in q["studies"]]
    q["studies"].insert(next((i for i, e in enumerate(started) if e in behind), len(started)), entry)
    q["rejected"] = None
    print(f"job_chain: started '{camp_name}/{study_name}'", flush=True)
    return True


class Launch(NamedTuple):
    """What a worker needs to run one trial: its effective config dict, where it lives, its place in the phase's
    launch order (for the logs), and the study's no-progress retry allowance."""
    cfg_dict: dict
    dpath_trial: object
    idx_trial: int
    n_trials: int
    max_retries: int

def launch(pool: Pool, trial: Trial) -> Launch:
    """Build a claimed trial's launch, exactly as campaign_runner._run_phase does for the same trial of the same
    plan: the coord's overrides.json written, and the config dict laid over its study's frozen snapshot -- its
    live params re-read off the config files first, as campaign_runner re-reads them before every trial
    (campaign_runner._refresh_live). A claimed trial is in the published plan: a plan that drops it waits for its
    owner (_replan)."""
    camp_name, study_name, phase, dataset, arm, coord, n = trial
    entry = _entry(load_json(pool.fpath_queue), camp_name, study_name)
    plan = _plan(entry["phases"][phase])
    cfg, arms, coords, cfg_snapshot = _defn(entry["text"], camp_name, study_name)
    cr._refresh_live(cfg_snapshot, cr._fpath_study_config(camp_name, study_name),
                     check=lambda fresh: cr._Study(camp_name, study_name, fresh)._check(cfg, arms, coords))
    seed = plan.seeds[n - 1]
    trials = plan.trials()
    arm_payload, coord_payload = dict(plan.arms)[arm], dict(plan.coords)[coord]
    dpath_phase = cr._dpath_phase(camp_name, study_name, phase)
    cr._write_overrides(cr._dpath_coord(dpath_phase, dataset, arm, coord), arm_payload, coord_payload)
    idx_trial = trials.index((dataset, arm, coord, seed)) + 1
    chkpt_stop = plan.chkpt_stops[(dataset, arm, coord)] if plan.chkpt_stops is not None else None
    cfg_dict = cr._build_trial_cfg_dict(cfg_snapshot, camp_name, study_name, phase, arm, coord,
                                        {**arm_payload, **coord_payload},
                                        seed, dataset, n - 1, idx_trial, len(trials), chkpt_stop=chkpt_stop)
    return Launch(cfg_dict, cr._dpath_trial(dpath_phase, dataset, arm, coord, seed), idx_trial, len(trials),
                  cfg_snapshot["hardware"]["max-retries"])
