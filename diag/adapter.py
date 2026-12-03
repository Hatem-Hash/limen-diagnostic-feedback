"""XLand adapter that trains exactly like LIMEN and also records a behaviour rollout.

`run_training` repeats limen.train.run_training step for step (same functions, same seeds,
same order), then runs the recording rollout with its own seed. Returned metrics are LIMEN's
keys unchanged plus one extra key, "diag". LIMEN's prompts, archive and tracer only read
their own keys, so storing "diag" does not change what the baseline arm sees.

Training is split from what follows it (LIMEN's 50 fitness games, then our recording), so the
remote adapter below can train elsewhere and run the games on this machine.

Registered as adapter_type "xminigrid_diag" (trains in this process) and
"xminigrid_diag_remote" (trains through `settings.GPU_EXECUTOR`; see diag/remote_train.py).
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Dict, List

import jax
from flax.jax_utils import replicate, unreplicate

from limen.adapters import register_adapter
from limen.adapters.xminigrid import XMinigridAdapter
from limen.train import _run_success_eval, make_states, make_train

from diag import rollout, settings


class XMinigridDiagAdapter(XMinigridAdapter):

    def _train(self, config, interface, obs_dim, total_timesteps):
        """-> (final train state, loss_info, training_time). Identical to limen.train.run_training."""
        rng, env, env_params, init_hstate, train_state = make_states(
            config, self, interface, obs_dim, total_timesteps
        )
        rng = jax.random.split(rng, num=jax.local_device_count())
        train_state = replicate(train_state, jax.local_devices())
        init_hstate = replicate(init_hstate, jax.local_devices())
        train_fn = make_train(env, env_params, config, total_timesteps, self.compute_success)
        t = time.time()
        train_info = jax.block_until_ready(train_fn(rng, train_state, init_hstate))
        training_time = time.time() - t
        return unreplicate(train_info["runner_state"][1]), unreplicate(train_info["loss_info"]), training_time

    def _train_seeds(self, configs, interface, obs_dim, total_timesteps) -> List[tuple]:
        """Train the same design once per config (one per seed)."""
        return [self._train(c, interface, obs_dim, total_timesteps) for c in configs]

    def _metrics(self, config, interface, obs_dim, total_timesteps, final_train_state, loss_info, training_time):
        # --- identical to limen.train.run_training from the fitness eval on ---
        returns = loss_info["eval/returns"]
        lengths = loss_info["eval/lengths"]
        success_rates = loss_info["eval/success_rate"]
        final_success_rate = _run_success_eval(
            config, self, interface, obs_dim, final_train_state,
            num_episodes=config.training.eval_episodes_for_fitness,
        )
        metrics = {
            "final_return": float(returns[-1]),
            "final_length": float(lengths[-1]),
            "success_rate": final_success_rate,
            "learning_curve": [float(r) for r in returns],
            "success_curve": [float(s) for s in success_rates],
            "training_time": training_time,
        }
        # --- addition: behaviour recording (separate seed; does not touch the above) ---
        # A recording failure must not turn a valid training result into a failure.
        t = time.time()
        try:
            key = jax.random.key(config.training.seed + settings.SEED_OFFSET)
            rec = rollout.record(self, interface, final_train_state, config, key, settings.EPISODES)
            diag = rollout.summarize(rec, config.training.eval_max_steps, self.num_actions(self._make_base_env()[1]))
            ent = [float(e) for e in loss_info["entropy"]]
            diag["train_entropy_first"] = ent[0] if ent else None
            diag["train_entropy_last"] = ent[-1] if ent else None
        except Exception as e:  # noqa: BLE001
            diag = {"recording_error": f"{type(e).__name__}: {e}"[:500]}
        diag["recording_time"] = time.time() - t
        # LIMEN calls this once with the screening budget; full training goes through
        # run_training_multi_seed, which relabels the averaged summary as "full".
        diag["training_stage"] = "screening" if total_timesteps == config.training.total_timesteps else "full"
        diag["training_steps"] = int(total_timesteps)
        metrics["diag"] = diag
        return metrics

    def run_training(self, config, interface, obs_dim, total_timesteps=None) -> Dict[str, Any]:
        if total_timesteps is None:
            total_timesteps = config.training.total_timesteps
        (trained,) = self._train_seeds([config], interface, obs_dim, total_timesteps)
        return self._metrics(config, interface, obs_dim, total_timesteps, *trained)

    def run_training_multi_seed(self, config, interface, obs_dim, total_timesteps=None, num_seeds=None):
        # --- identical to EnvAdapter.run_training_multi_seed, plus collecting "diag" ---
        tc = config.training
        n = num_seeds or tc.num_seeds
        if n <= 1:
            return self.run_training(config, interface, obs_dim, total_timesteps)
        T = total_timesteps if total_timesteps is not None else tc.total_timesteps
        configs = [dataclasses.replace(config, training=dataclasses.replace(tc, seed=tc.seed + i)) for i in range(n)]
        trained = self._train_seeds(configs, interface, obs_dim, T)
        all_success, all_return, all_length, all_curves, diags = [], [], [], [], []
        total_time = 0.0
        for mod_config, tr in zip(configs, trained):
            m = self._metrics(mod_config, interface, obs_dim, T, *tr)
            all_success.append(m["success_rate"])
            all_return.append(m["final_return"])
            all_length.append(m["final_length"])
            total_time += m.get("training_time", 0.0)
            if m.get("success_curve"):
                all_curves.append(m["success_curve"])
            diags.append(m["diag"])
        avg_curve = []
        if all_curves:
            min_len = min(len(c) for c in all_curves)
            avg_curve = [sum(c[j] for c in all_curves) / n for j in range(min_len)]
        return {
            "final_return": sum(all_return) / n,
            "final_length": sum(all_length) / n,
            "success_rate": sum(all_success) / n,
            "success_curve": avg_curve,
            "learning_curve": [],
            "training_time": total_time,
            "diag": dict(rollout.average(diags), training_stage="full", seeds=n),
        }


class XMinigridDiagRemoteAdapter(XMinigridDiagAdapter):
    """Builds the training program here, trains through the GPU executor (all seeds of a design in
    one call, compiled once), then runs LIMEN's fitness games and our recording here."""

    # One call per design: when on, a design's screening call also trains its full-training
    # seeds, in the same GPU call; the full stage then reuses those outputs if, and only if, the program and
    # inputs it would send are exactly the ones already trained. Results are unchanged; set per search by
    # diag/run_experiment.py --one-call-per-design.
    ONE_CALL_PER_DESIGN = False
    _ahead = None

    def _program(self, configs, interface, obs_dim, total_timesteps):
        from diag import remote_train
        blob, first_inputs, ctx = remote_train.prepare(configs[0], self, interface, obs_dim, total_timesteps,
                                                       platforms=settings.EXPORT_PLATFORMS)
        inputs, bases = [first_inputs], [ctx["base_train_state"]]
        for c in configs[1:]:
            packed, base = remote_train.seed_inputs(c, self, interface, obs_dim, total_timesteps)
            inputs.append(packed)
            bases.append(base)
        return blob, inputs, bases, ctx

    @staticmethod
    def _program_text(blob):
        """The exported program without its source locations (debug metadata only: the same design built
        from two call sites differs in nothing else; checked 2026-10-24)."""
        import re
        from jax import export as jex
        text = re.sub(r"loc\([^\n]*?\)|#loc\d*[^\n]*", "", jex.deserialize(bytearray(blob)).mlir_module())
        return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())

    def _same(self, blob, inputs):
        import numpy as np
        from diag import remote_train
        a = self._ahead
        if a is None or len(a["inputs"]) != len(inputs) or self._program_text(a["blob"]) != self._program_text(blob):
            return False
        return all(len(x) == len(y) and all(np.array_equal(p, q) for p, q in zip(x, y))
                   for x, y in zip(map(remote_train.unpack, a["inputs"]), map(remote_train.unpack, inputs)))

    def _train_seeds(self, configs, interface, obs_dim, total_timesteps):
        from diag import remote_train
        blob, inputs, bases, ctx = self._program(configs, interface, obs_dim, total_timesteps)
        tc = configs[0].training
        ahead_job = None
        if (self.ONE_CALL_PER_DESIGN and len(configs) == 1 and total_timesteps == tc.total_timesteps
                and tc.num_seeds > 1 and tc.total_timesteps_full):
            # the full stage's configs, exactly as run_training_multi_seed builds them
            full_cfgs = [dataclasses.replace(configs[0], training=dataclasses.replace(tc, seed=tc.seed + i))
                         for i in range(tc.num_seeds)]
            fblob, finputs, _, _ = self._program(full_cfgs, interface, obs_dim, tc.total_timesteps_full)
            ahead_job = (fblob, finputs)
        reused = self._same(blob, inputs)
        t = time.time()
        if reused:
            outputs, timing = self._ahead["outputs"], dict(self._ahead["timing"], reused_from_screening_call=True)
            self._ahead = None
        elif ahead_job:
            (outputs, timing), (f_out, f_timing) = _execute(None, None, jobs=[(blob, inputs), ahead_job])
            timing = dict(timing, ahead_ok=f_out is not None, ahead_error=f_timing.get("error"))
            self._ahead = (None if f_out is None else
                           {"blob": ahead_job[0], "inputs": ahead_job[1], "outputs": f_out, "timing": f_timing})
        else:
            self._ahead = None
            outputs, timing = _execute(blob, inputs)
        wall = time.time() - t
        results = []
        for out, base in zip(outputs, bases):
            final_ts, loss_info = remote_train.finish(out, dict(ctx, base_train_state=base))
            # training_time: the call's wall time shared across its seeds (includes compile, like LIMEN's)
            results.append((final_ts, loss_info, wall / len(outputs)))
        self.last_remote_timing = dict(timing, wall_s=wall, pc_prepare_s=ctx["prepare_s"])
        # logging only (2026-10-24): where each GPU call's time goes, for cost analysis
        from diag import run_log
        run_log.note("gpu_call", seeds=len(outputs), total_timesteps=total_timesteps, **self.last_remote_timing)
        return results


def _execute(blob, inputs, jobs=None):
    """Run an exported training program: on Modal (deployed worker) or in this process (tests).
    With `jobs` (option A), run several programs in one call instead; returns one (outputs, timing) per job.

    Failure policy:
    - an error caused by the design itself (remote exception, 40-min function timeout) is re-raised once,
      so LIMEN records that candidate as failed, as stock LIMEN would;
    - an infrastructure problem (network, Modal outage, capacity) is retried with growing waits for up to
      settings.REMOTE_OUTAGE_WAIT_S; if it persists, or the worker is missing / not authorised, the search
      stops with SystemExit (LIMEN does not catch it, and the unfinished round was never checkpointed, so
      `--resume` redoes it). This keeps an outage from silently using up rounds in one version only.
    """
    if settings.GPU_EXECUTOR == "local":
        from diag import remote_train
        return remote_train.run_exported_many(jobs) if jobs else remote_train.run_exported(blob, inputs)
    import modal
    import modal.exception as mx
    stop_now = (mx.NotFoundError, mx.AuthError, mx.PermissionDeniedError)
    infra = (mx.ConnectionError, mx.InternalFailure, mx.InternalError, mx.ServiceError, mx.ResourceExhaustedError,
             mx.ClientClosed, mx.TimeoutError, ConnectionError, OSError)
    waited, wait = 0, 30
    while True:
        try:
            name, args = ("train_many", (jobs,)) if jobs else ("train", (blob, inputs))
            call = _l4_first(modal, name, args)
            return _spawn_and_poll(modal.Function.from_name(settings.MODAL_APP, name), args, infra, mx, call=call)
        except mx.FunctionTimeoutError:
            raise  # the design's own training ran too long: a candidate failure, as in stock LIMEN
        except Exception as e:  # noqa: BLE001
            # An expired short-lived login token is not a missing key: retried like an outage.
            expired = isinstance(e, mx.AuthError) and "expired" in str(e).lower()
            if isinstance(e, stop_now) and not expired:
                raise SystemExit(f"[diag] Modal worker unavailable ({type(e).__name__}: {e}). Deploy modal_app/worker.py, "
                                 f"then resume the search with --resume.")
            # Network-library errors (e.g. h2 ProtocolError) are outages too,
            # not the design's fault; anything else is the design's own error, as before.
            if not (expired or _is_outage(e, infra)):
                raise
            if waited >= settings.REMOTE_OUTAGE_WAIT_S:
                raise SystemExit(f"[diag] Modal unreachable for {waited} s ({type(e).__name__}: {e}); "
                                 f"search stopped, resume with --resume.")
            time.sleep(wait)
            waited += wait
            wait = min(wait * 2, 600)


def _l4_first(modal, name, args):
    """L4 first: spawn the call on the L4-only worker and wait up to settings.L4_FIRST_S for it to
    start (the worker puts the call's token in a Modal Dict when it starts). Returns that call if it started, or
    None after cancelling it, so the caller sends the work to settings.MODAL_APP (the L4-then-A10 fallback).
    Off when MODAL_APP is the L4-only worker itself or L4_FIRST_S is 0. Any error here also returns None."""
    if settings.MODAL_APP == settings.MODAL_APP_L4 or settings.L4_FIRST_S <= 0:
        return None
    import uuid
    from diag import run_log
    t0, call = time.time(), None
    try:
        token = uuid.uuid4().hex
        marks = modal.Dict.from_name("limen-call-started", create_if_missing=True)
        call = modal.Function.from_name(settings.MODAL_APP_L4, name).spawn(*args, token=token)
        while time.time() - t0 < settings.L4_FIRST_S:
            time.sleep(15)
            if marks.get(token):
                run_log.note("gpu_route", worker=settings.MODAL_APP_L4, waited_s=time.time() - t0)
                return call
        # terminate_containers: if the call started in the last moments, Modal's cancel can
        # stop it halfway through its imports; ending that container keeps it from serving a later call broken.
        call.cancel(terminate_containers=True)
        call = None
        run_log.note("gpu_route", worker=settings.MODAL_APP, waited_s=time.time() - t0, reason="no L4 started")
    except Exception as e:  # noqa: BLE001
        if call is not None:
            try:
                call.cancel(terminate_containers=True)
            except Exception:  # noqa: BLE001
                pass
        run_log.note("gpu_route", worker=settings.MODAL_APP, waited_s=time.time() - t0, reason=f"error: {e!r}"[:200])
    return None


def _is_outage(e, infra):
    # Network-library errors (e.g. h2 ProtocolError) are outages too.
    return isinstance(e, infra) or type(e).__module__.split(".")[0] in ("h2", "grpclib", "hpack", "httpcore")


def _spawn_and_poll(fn, args, infra, mx, call=None):
    """fn.remote(*args), but robust to a connection that drops without an error.

    A dropped connection can leave .remote() waiting for
    hours with nothing running on Modal. Now the call is spawned and its result polled in bounded steps, each
    in a daemon thread with a hard deadline. A network error while polling re-polls the same call. No result
    after REMOTE_CALL_MAX_S (the worker's own 40-min limit plus margin) is an outage (the caller resubmits).
    A spawn that hangs past its deadline, or a poll that does so REMOTE_STUCK_POLLS times in a row, means this process's connection is
    dead: the process exits with REMOTE_LOST_EXIT, and experiments/run_batch.py resumes the search from its
    last saved round (the unfinished round was never checkpointed, as with any --resume).
    """
    import os
    import threading

    def bounded(f):
        """-> ("r", value) | ("e", exception) | ("hung", None): f() in a daemon thread with a hard deadline."""
        box = {}

        def run():
            try:
                box["r"] = f()
            except BaseException as e:  # noqa: BLE001
                box["e"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(settings.REMOTE_POLL_S + settings.REMOTE_POLL_GRACE_S)
        return ("hung", None) if t.is_alive() else (("r", box["r"]) if "r" in box else ("e", box["e"]))

    def lost(started):
        from diag import run_log
        run_log.note("gpu_call_lost", waited_s=time.time() - started)
        print(f"[diag] Modal connection lost (no answer for {time.time() - started:.0f} s); exiting with code "
              f"{settings.REMOTE_LOST_EXIT} so the batch runner resumes the search.", flush=True)
        os._exit(settings.REMOTE_LOST_EXIT)

    started = time.time()
    if call is None:  # else: a call already spawned and started (_l4_first)
        kind, call = bounded(lambda: fn.spawn(*args))
        if kind == "hung":
            lost(started)
        if kind == "e":
            raise call  # classified by the caller (outage: resubmitted after a wait)
    stuck = 0
    while True:
        kind, out = bounded(lambda: call.get(timeout=settings.REMOTE_POLL_S))
        if kind == "hung":
            stuck += 1
            if stuck >= settings.REMOTE_STUCK_POLLS:
                lost(started)
            continue
        stuck = 0
        if kind == "r":
            return out
        if isinstance(out, mx.FunctionTimeoutError):
            raise out
        no_output_yet = isinstance(out, (TimeoutError, mx.TimeoutError)) and not isinstance(out, mx.OutputExpiredError)
        if no_output_yet or _is_outage(out, infra):
            if time.time() - started > settings.REMOTE_CALL_MAX_S:
                raise ConnectionError(f"no result from Modal call after {time.time() - started:.0f} s ({type(out).__name__})")
            if not no_output_yet:
                time.sleep(30)
            continue
        raise out


register_adapter("xminigrid_diag", XMinigridDiagAdapter)
register_adapter("xminigrid_diag_remote", XMinigridDiagRemoteAdapter)
