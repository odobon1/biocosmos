"""
How a pool reproduces: each worker's own, independent decisions to submit more workers. Two separate things.

ORDINARY REPLENISHMENT (replenish): at a worker's startup and then on its timer -- never at a trial boundary -- it
submits up to

    min(spawn_size,  max_jobs - sessions,  uncovered demand)

`sessions` are this pool's pending + active jobs in the shared scheduler snapshot; `uncovered demand` is the
eligible work nobody is on (claimable trials, plus trials whose owner's job is gone) minus the sessions that are
not busy training one (pending, starting or idle: each will take a trial). So the pool stops growing once the
remaining work is covered. Workers decide without coordinating, so the target can be overshot by concurrent
decisions; what cannot happen is one decision counting the queue as it was before another's submission (the
snapshot must postdate the pool's last submission attempt: sched.Scheduler.snapshot).

GPU TYPE. Each job asks for one of slurm.gpu's types, picked as it is submitted: the type the fewest of the pool's
QUEUED jobs ask for -- its pending ones, as the snapshot shows them, plus those the same check has just submitted;
a job that runs is in no queue, whatever it runs on -- and among types with equally many, the one listed first.
So a pool's queue holds its types evenly, the earlier listed first, and whichever type the cluster frees next has
a job waiting for it. A successor is picked for the same way, off a snapshot newer than the pool's last
submission: its submission waits for one (a list of one type is that type, whatever is queued).

TIMEOUT CONTINUATION (handoff_tick, depart): a worker leaving because its allocation is ending gets at most ONE
accepted successor (held by the scheduler until this job has ended: --dependency=afterany), if it leaves work
behind and its session is not one the pool has OVER max_jobs. At the target or under it the successor is submitted
whatever the session count: it replaces a session rather than adding one. Over it -- max_jobs was lowered under a
running pool, or concurrent decisions overshot it -- the surplus sessions go unreplaced as their allocations end
('over-target'), which is how a pool comes down to a lowered target. The surplus sessions are the soonest-ending of
the pool's started sessions, as many as it has over the target (_surplus): a rule every worker reads the same off a
snapshot, so sessions that leave together shed the surplus between them, and not each its own session. A successor
still queued behind its session is that session, not one more. Ordinary replenishment stops for good the moment the
worker starts leaving. Only after a CONFIRMED job-cap refusal, and only once the worker's trial has stopped and its
claims are released, may it requeue its own job instead (same job id, no new submission slot); never both. The
session the chain was started in by hand never requeues itself: restarted, that job would run the command it was
started with again -- and start a second pool.

Every submission and every requeue first takes a unit of the pool's continuation budget, durably (store.Pool.
reserve; handed back if the submission then isn't attempted at all: refund), which is also where a pool whose
budget can't be read or written says no; a worker whose own storage has
failed submits nothing at all (blocked). Refusals are never retried in a loop: a refused batch ends there and the
next checks are sat out (1, 2, 4, 8, then 16 at a time, until a submission is accepted again), and a submission
whose outcome is unknown blocks every further one until a snapshot taken after it has shown whether its job exists.
"""

import time
import uuid

from utils.job_chain import config, queue
from utils.job_chain.store import Journal, Pool


class Spawner:

    def __init__(self, pool: Pool, scheduler, ident: dict, journal: Journal):
        self.pool = pool
        self.scheduler = scheduler
        self.ident = ident
        self.journal = journal
        self.blocked = False  # the worker's own storage latch: nothing is submitted or requeued once it is set
        self.leaving = False  # the worker has started leaving: ordinary replenishment is over
        self.successor = None  # the continuation's outcome, None while open: 'accepted' | 'not-needed' | 'over-target' | 'denied' | 'cap' | 'gave-up'
        self._skip = 0  # replenishment checks still to sit out (backoff)
        self._refusals = 0  # refused batches in a row: the rung of the backoff ladder
        self._ambiguous = None  # (token, when): a submission of unknown outcome, to reconcile before any other
        self._attempts = 0  # successor submissions made
        self._next_attempt_at = 0.0
        self._requeue_denied = ident["job"] == scheduler.first_job  # not the chain's to requeue (module docstring)

    # ---- ordinary replenishment ----

    def replenish(self, cfg) -> int:
        """One replenishment check (module docstring). Returns the number of submissions accepted."""
        if self.leaving or self.blocked:
            return 0
        if self._skip > 0:
            self._skip -= 1
            return 0
        try:
            if self.pool.budget() <= 0:
                return 0
        except (OSError, ValueError):
            return 0  # a budget that can't be read: nothing reproduces
        if not self._reconciled():
            return 0
        view = queue.view(self.pool)
        jobs = self.scheduler.snapshot()
        if jobs is None:
            return 0  # unknown is not "no sessions"
        sessions = self.scheduler.sessions(jobs)
        n = min(cfg.spawn_size, cfg.max_jobs - len(sessions), self.uncovered(view, jobs))
        queued = self._queued(cfg, sessions)
        accepted = 0
        for _ in range(n):
            gpu = min(queued, key=queued.get)  # the fewest queued; among equals, the first listed
            outcome = self._submit(cfg, "spawn", gpu, sessions=len(sessions))
            if outcome != "accepted":  # a denied, refused, unknown or unattempted submission ends the batch
                if outcome in ("cap", "transient"):
                    self._refusals += 1
                    self._skip = min(2 ** (self._refusals - 1), 16)
                break
            accepted += 1
            queued[gpu] += 1  # the job just submitted is queued too
            self._refusals = 0
        return accepted

    def _queued(self, cfg, sessions: list[dict]) -> dict:
        """{GPU type: how many of the pool's queued jobs ask for it}, over slurm.gpu's types in the order listed
        (module docstring). `sessions`: the pool's jobs in a snapshot, of which the pending ones are queued."""
        asked = [job["gres"].split(":") for job in sessions if job["state"] == "PENDING"]  # gres/gpu:<type>:<count>
        return {gpu: sum(gpu in gres for gres in asked) for gpu in cfg.slurm["gpu"]}

    def _submit(self, cfg, event: str, gpu: str, after: str | None = None, **fields) -> str | None:
        """One submission, a replenishment's or a successor's (`after`: sched.Scheduler.submit), on GPUs of type
        `gpu`: a unit of the continuation budget taken first, the job submitted under a new token, and its outcome
        journaled as `event`, with `gpu` and `fields`. Returns that outcome, what follows from it for either kind
        already done -- the unit handed back for a submission not attempted ('throttled'), an unknown outcome
        ('ambiguous') kept to be reconciled before anything else is submitted (_reconciled) -- or None when the
        budget refused the unit (journaled as `<event>-denied`)."""
        ok, why = self.pool.reserve()
        if not ok:
            self.journal.write(f"{event}-denied", why=why)
            return None
        token = uuid.uuid4().hex
        outcome, job = self.scheduler.submit(cfg, token, gpu, after=after)
        self.journal.write(event, outcome=outcome, job=job, token=token, gpu=gpu, **fields)
        if outcome == "throttled":
            self.pool.refund(cfg.continuation_budget)
        elif outcome == "ambiguous":
            self._ambiguous = (token, time.time())
        return outcome

    def uncovered(self, view: queue.View, jobs: list[dict]) -> int:
        """Eligible work nobody is on, less the sessions free to take it (module docstring)."""
        live = {job["job"] for job in jobs}  # every live job of the user's, the pool's or not
        sessions = {job["job"] for job in self.scheduler.sessions(jobs)}
        busy, orphaned = set(), 0
        for _, state in view.owned():
            owner = state["owner"]
            if owner["exec"]["job"] in sessions and owner["stage"] == "train":
                busy.add(owner["exec"]["job"])
            elif owner["exec"]["job"] not in live and state["quarantine"] is None:
                orphaned += 1  # its owner's job is gone from the queue: someone will have to take it over
        return len(view.claimable()) + orphaned - (len(sessions) - len(busy))

    def _reconciled(self) -> bool:
        """Whether no submission of unknown outcome is outstanding -- settling the one that is, if a snapshot taken
        after it can be had: either its job is there or it does not exist, and the session count is right again
        both ways. Until then: False, and nothing else is submitted."""
        if self._ambiguous is None:
            return True
        token, when = self._ambiguous
        jobs = self.scheduler.snapshot(newer_than=when)
        if jobs is None:
            return False
        found = self.scheduler.find(jobs, token)
        self.journal.write("reconciled", token=token, job=found["job"] if found is not None else None)
        self._ambiguous = None
        if found is not None and self.leaving:
            self.successor = "accepted"
        return True

    # ---- timeout continuation ----

    def handoff_tick(self, cfg, needed: bool) -> None:
        """One step toward this departing worker's successor; a no-op once the continuation is settled
        (self.successor). `needed`: whether the worker leaves work behind. A worker whose session is one the pool
        has over its job target gets none ('over-target': _surplus). Attempts are spaced out and capped
        (SUCCESSOR_ATTEMPTS); a confirmed refusal does not use up the one acceptance, an unknown outcome is
        reconciled before another attempt, an attempt with no snapshot to go by (the pool's sessions to count, its
        queue to pick the GPU type by) is left to a later tick, and a confirmed job-cap refusal settles on 'cap'
        -- the requeue fallback, taken at departure (depart) -- unless this worker's job is not one to requeue
        (the session the chain was started in, or one whose requeue was denied)."""
        if self.successor is not None:
            return
        if not needed:
            self.successor = "not-needed"
        elif self.blocked:
            self.successor = "denied"
        elif time.time() < self._next_attempt_at or not self._reconciled() or self.successor is not None:
            return
        elif self._attempts >= config.SUCCESSOR_ATTEMPTS:
            self.successor = "gave-up"
        else:
            # more than one type: the queue is counted by type, off a snapshot newer than the pool's last submission.
            # One type: only the sessions are counted, which any snapshot the pool has will do for (a successor
            # queued since is no session more)
            jobs = self.scheduler.snapshot() if len(cfg.slurm["gpu"]) > 1 else self.scheduler.snapshot(newer_than=0.0)
            if jobs is None:
                return  # unknown is not "nothing queued", nor "at the target"
            sessions = self.scheduler.sessions(jobs)
            if self._surplus(cfg, sessions):
                self.successor = "over-target"
                self.journal.write("continuation", outcome=self.successor)
                return
            queued = self._queued(cfg, sessions)
            outcome = self._submit(cfg, "successor", min(queued, key=queued.get), after=self.ident["job"])
            if outcome is None:
                self.successor = "denied"
                return
            self._next_attempt_at = time.time() + config.WARNING_MARGIN_S / (4 * config.SUCCESSOR_ATTEMPTS)
            if outcome != "throttled":  # one not attempted (the pool's request budget, or its lock, was not to be had) uses up no attempt
                self._attempts += 1
            if outcome == "accepted":
                self.successor = "accepted"
            elif outcome == "cap" and not self._requeue_denied:
                self.successor = "cap"
            return
        self.journal.write("continuation", outcome=self.successor)

    def _surplus(self, cfg, sessions: list[dict]) -> bool:
        """Whether this departing worker's session is one the pool has over its job target (module docstring):
        among the soonest-ending of its started sessions, as many as it has over max_jobs. `sessions`: the pool's
        jobs in a snapshot. One that is not there as started (it always is: it runs) is not surplus."""
        live = {job["job"] for job in sessions}
        standing = [job for job in sessions if job["after"] not in live]  # a successor queued behind a session is that session
        started = sorted((job for job in standing if job["state"] != "PENDING"), key=lambda job: (job["end"], job["job"]))
        over = max(len(standing) - cfg.max_jobs, 0)
        return any(job["job"] == self.ident["job"] for job in started[:over])

    def depart(self, cfg, needed: bool, deadline: float | None) -> None:
        """The worker's last act, once its trial has stopped and its claims are released: settle the continuation
        (what is left of the successor attempts, within the time left), then take the requeue fallback if that is
        what it settled on. The requeue is decided on disk before it is issued -- the budget unit taken, the
        journal entry written -- because an accepted requeue kills this process on the spot. A denied requeue
        reopens the successor path; a requeue of unknown outcome ends it: never a successor on top of a requeue
        that may have gone through."""
        self._settle(cfg, needed, deadline)
        if self.successor != "cap":
            return
        ok, why = (False, "this worker's storage latch") if self.blocked else self.pool.reserve()
        if not ok:
            self.journal.write("requeue-denied", why=why)
            return
        if not self.journal.write("requeue", job=self.ident["job"], restart=self.ident["restart"]):
            return
        outcome = self.scheduler.requeue(self.ident["job"])
        self.journal.write("requeue-returned", outcome=outcome)  # only reached when the requeue did not take this process down
        if outcome == "denied":
            self._requeue_denied, self.successor = True, None
            self._settle(cfg, needed, deadline)

    def _settle(self, cfg, needed: bool, deadline: float | None) -> None:
        end = time.time() + config.WARNING_MARGIN_S
        if deadline is not None:
            end = min(end, deadline)
        while self.successor is None and time.time() < end:
            self.handoff_tick(cfg, needed)
            time.sleep(0.2)
        if self.successor is None:
            self.successor = "gave-up"  # unresolved in time: continuity is lost rather than a second job risked
            self.journal.write("continuation", outcome=self.successor)
