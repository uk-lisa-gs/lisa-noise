# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

import logging
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pycondor

logger = logging.getLogger(__name__)


# ── Shared job description ────────────────────────────────────────────────────


@dataclass
class JobSpec:
    """Scheduler-agnostic description of the pipeline jobs.

    Built once from config; consumed by each scheduler backend.
    """

    executable: str
    config_path: Path
    output_dir: Path
    log_dir: Path
    submit_dir: Path
    n_segments: int
    request_memory: str
    request_cpus: str
    accounting_tag: str  # empty string means no tag

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        config_path: str,
        n_segments: int,
        scheduler: str = "condor",
    ) -> JobSpec:
        config_abspath = Path(config_path).expanduser().resolve()
        config_dir = config_abspath.parent

        # already absolute: load_config resolves it against the config file
        output_dir = Path(str(config["general"]["output_directory"]))

        scheduler_cfg = config.get(scheduler, {})
        env_path_cfg = str(scheduler_cfg.get("environment_path", "")).strip()
        if env_path_cfg:
            env_path = Path(env_path_cfg).expanduser()
            env_path = (
                env_path
                if env_path.is_absolute()
                else (config_dir / env_path).resolve()
            )
            executable = str(env_path / "lisa-noise-pipe")
        else:
            executable = "lisa-noise-pipe"

        return cls(
            executable=executable,
            config_path=config_abspath,
            output_dir=output_dir,
            log_dir=output_dir / "logs",
            submit_dir=output_dir / "submit",
            n_segments=n_segments,
            request_memory=str(scheduler_cfg.get("request_memory", "4 GB")),
            request_cpus=str(scheduler_cfg.get("request_cpus", 1)),
            accounting_tag=str(scheduler_cfg.get("accounting_tag", "")).strip(),
        )

    def run_args(self, segment_idx: int, part: str | None = None) -> str:
        """Arguments of one job; ``part`` is a channel ("A") or a pair ("AE")."""
        args = f"run --config {self.config_path} --segment {segment_idx}"
        if part is None:
            return args
        return f"{args} {'--channel' if len(part) == 1 else '--pair'} {part}"

    def collect_args(self) -> str:
        return f"collect --config {self.config_path}"


# ── Condor backend ────────────────────────────────────────────────────────────


def build_condor(
    config: dict[str, Any],
    config_path: str,
    n_segments: int,
    submit: bool,
    parts: Sequence[str | None] = (None,),
) -> None:
    """Write Condor submit files and a DAGMan DAG via pycondor, then optionally submit."""
    spec = JobSpec.from_config(config, config_path, n_segments)

    extra_lines = (
        [f"accounting_group = {spec.accounting_tag}"] if spec.accounting_tag else None
    )

    shared = dict(
        executable=spec.executable,
        request_memory=spec.request_memory,
        request_cpus=spec.request_cpus,
        extra_lines=extra_lines,
        submit=str(spec.submit_dir),
        log=str(spec.log_dir),
        output=str(spec.log_dir),
        error=str(spec.log_dir),
    )

    dag = pycondor.Dagman(name="pipeline", submit=str(spec.submit_dir))

    run_job = pycondor.Job(name="run", dag=dag, **shared)
    for i in range(spec.n_segments):
        for part in parts:
            name = f"segment_{i}_{part}" if part else f"segment_{i}"
            run_job.add_arg(spec.run_args(i, part), name=name)

    collect_job = pycondor.Job(
        name="collect", arguments=spec.collect_args(), dag=dag, **shared
    )

    collect_job.add_parent(run_job)
    dag.build(makedirs=True, fancyname=False)

    logger.info(
        "Condor DAG → %s  (%d segment jobs + collect)",
        spec.submit_dir / "pipeline.submit",
        n_segments * len(parts),
    )

    if submit:
        result = dag.submit_dag(fancyname=False)
        if result.returncode != 0:
            sys.exit(f"condor_submit_dag failed (return code {result.returncode})")


# ── Slurm backend ─────────────────────────────────────────────────────────────


def build_slurm(
    config: dict[str, Any],
    config_path: str,
    n_segments: int,
    submit: bool,
    parts: Sequence[str | None] = (None,),
) -> None:
    """Write a Slurm array script (one task per segment and part) and a collect
    script that runs after all tasks succeed, then optionally submit them."""
    spec = JobSpec.from_config(config, config_path, n_segments, scheduler="slurm")
    slurm_cfg = config.get("slurm", {})

    memory = re.sub(r"\s+|i?b$", "", spec.request_memory.strip(), flags=re.IGNORECASE)
    options = {
        "mem": memory,
        "cpus-per-task": spec.request_cpus,
        "account": spec.accounting_tag,
        "partition": str(slurm_cfg.get("partition", "")).strip(),
        "time": str(slurm_cfg.get("time_limit", "")).strip(),
    }
    shared = [f"#SBATCH --{key}={value}" for key, value in options.items() if value]

    tasks = [spec.run_args(i, part) for i in range(spec.n_segments) for part in parts]
    run_lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=lisa-noise-run",
        f"#SBATCH --array=0-{len(tasks) - 1}",
        f"#SBATCH --output={spec.log_dir}/run_%A_%a.log",
        *shared,
        "",
        "TASKS=(",
        *[f'    "{task}"' for task in tasks],
        ")",
        f"{spec.executable} ${{TASKS[$SLURM_ARRAY_TASK_ID]}}",
    ]
    collect_lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=lisa-noise-collect",
        f"#SBATCH --output={spec.log_dir}/collect_%j.log",
        *shared,
        "",
        f"{spec.executable} {spec.collect_args()}",
    ]

    spec.log_dir.mkdir(parents=True, exist_ok=True)
    spec.submit_dir.mkdir(parents=True, exist_ok=True)
    run_script = spec.submit_dir / "run.sbatch"
    collect_script = spec.submit_dir / "collect.sbatch"
    run_script.write_text("\n".join(run_lines) + "\n")
    collect_script.write_text("\n".join(collect_lines) + "\n")
    logger.info("Slurm array → %s  (%d tasks + collect)", run_script, len(tasks))

    if not submit:
        logger.info(
            "To submit: sbatch %s, then, once it has finished, sbatch %s",
            run_script,
            collect_script,
        )
        return

    run_id = _sbatch(run_script)
    collect_id = _sbatch(
        collect_script, f"--dependency=afterok:{run_id}", "--kill-on-invalid-dep=yes"
    )
    logger.info("Submitted array job %s and collect job %s", run_id, collect_id)


def _sbatch(script: Path, *options: str) -> str:
    """Submit a batch script and return its job id."""
    result = subprocess.run(
        ["sbatch", "--parsable", *options, str(script)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.exit(f"sbatch {script} failed: {result.stderr.strip()}")
    return result.stdout.strip().split(";")[0]
