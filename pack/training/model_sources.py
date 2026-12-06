"""Resolve each job model to an immutable local safetensors directory.

The runner downloads models before launching ms-swift and passes local paths,
so the executor never talks to a hub: only ``.safetensors`` weights, configs
and tokenizer files are fetched (no ``*.py`` or pickle weights), Hugging Face
snapshots are pinned to a commit, and download failures are classified before
any GPU work starts.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from checkpoints import atomic_json
from errors import ModelLoadError, NetworkError, TrainingInputError
from training_job import REVISION, model_reference

# Configs and tokenizer files: never repository Python code or pickles.
TOKENIZER_PATTERNS = (
    "*.json",
    "*.model",
    "*.txt",
    "*.tiktoken",
    "*.jinja",
)
SNAPSHOT_PATTERNS = ("*.safetensors",) + TOKENIZER_PATTERNS
# Hub responses that mean the request itself is wrong, not the network.
_INPUT_ERRORS = {
    "RepositoryNotFoundError",
    "GatedRepoError",
    "RevisionNotFoundError",
    "EntryNotFoundError",
    "NotExistError",
}


def _label(role: str) -> str:
    return "teacher model" if role == "teacher_model" else "base model"


def check_weights(directory: Path, role: str) -> None:
    try:
        complete = (directory / "config.json").is_file() and any(
            directory.glob("*.safetensors")
        )
    except PermissionError as error:
        raise ModelLoadError(
            f"The training container cannot read the {_label(role)} directory. "
            "Make it readable by the Worker's training user, for example with "
            "o+rx on the directory and o+r on its files."
        ) from error
    if not complete:
        raise ModelLoadError(
            f"The {_label(role)} needs a Transformers config.json and safetensors "
            "weights."
        )


def _download_error(error: Exception, role: str) -> Exception:
    names = {cls.__name__ for cls in type(error).__mro__}
    if names & _INPUT_ERRORS:
        return TrainingInputError(
            f"The {_label(role)} repository or revision was not found, or access "
            "was denied."
        )
    return NetworkError(
        f"Could not download the {_label(role)}. Check repository access and "
        "Worker connectivity."
    )


def _huggingface(model_id: str, revision: Optional[str], role: str) -> Path:
    from huggingface_hub import snapshot_download

    try:
        path = snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=list(SNAPSHOT_PATTERNS),
        )
    except Exception as error:
        raise _download_error(error, role) from error
    return Path(path)


def _modelscope(job, output: Path, role: str) -> Path:
    model_id = job[f"{role}_id"]
    # Retries must load the same immutable copy, even if the repository's
    # default branch has advanced. Each job owns its snapshot.
    directory = output / "model-snapshots" / role
    if not directory.resolve().is_relative_to(output.resolve()):
        raise TrainingInputError(
            "The ModelScope snapshot is outside the job directory."
        )
    marker = directory / ".training-model.json"
    if marker.is_file():
        if json.loads(marker.read_text(encoding="utf-8")) != {"repo": model_id}:
            raise TrainingInputError(
                "The saved ModelScope snapshot belongs to another model."
            )
        return directory
    if job["attempt"] > 1:
        raise TrainingInputError("The ModelScope snapshot needed to resume is missing.")
    from modelscope import snapshot_download

    try:
        snapshot_download(
            model_id=model_id,
            local_dir=str(directory),
            allow_patterns=list(SNAPSHOT_PATTERNS),
        )
    except Exception as error:
        raise _download_error(error, role) from error
    check_weights(directory, role)
    atomic_json(marker, {"repo": model_id})
    return directory


def resolve_model(
    job: Dict[str, Any], output: Path, role: str, revision: Optional[str]
) -> Tuple[Path, Optional[str]]:
    """Return the local directory and pinned revision for ``role``.

    Args:
        job: The validated job.
        output: The job's output directory, which owns ModelScope snapshots.
        role: ``model`` or ``teacher_model``.
        revision: The Hugging Face commit to load; for a retry this is the
            commit the first attempt resolved.

    Returns:
        ``(directory, revision)``; the revision is the resolved Hugging Face
        commit, or None for ModelScope and local models.
    """
    source = job.get(f"{role}_source")
    model_id = job[f"{role}_id"]
    if source == "local_path":
        directory = Path(model_reference(model_id, source))
        check_weights(directory, role)
        return directory, None
    if source == "modelscope":
        return _modelscope(job, output, role), None
    directory = _huggingface(model_id, revision, role)
    check_weights(directory, role)
    # snapshot_download returns ``.../snapshots/<commit>``.
    resolved = directory.name if REVISION.fullmatch(directory.name) else revision
    return directory, resolved


def _load_tokenizer(directory: Path, role: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(
            str(directory), trust_remote_code=False, local_files_only=True
        )
    except (OSError, ValueError) as error:
        label = "teacher" if role == "teacher_model" else "student"
        raise ModelLoadError(f"Could not read the OPD {label} tokenizer.") from error


def check_opd_tokenizers(student: Path, teacher: Path) -> None:
    """Fail before loading weights when teacher and student token IDs differ.

    GKD compares teacher and student distributions position by position over
    one shared vocabulary; mismatched IDs would train on nonsense.
    """
    student_tokenizer = _load_tokenizer(student, "model")
    teacher_tokenizer = _load_tokenizer(teacher, "teacher_model")
    if student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab() or (
        student_tokenizer.eos_token_id != teacher_tokenizer.eos_token_id
        or student_tokenizer.bos_token_id != teacher_tokenizer.bos_token_id
    ):
        raise TrainingInputError(
            "OPD requires identical token IDs for teacher and student."
        )
