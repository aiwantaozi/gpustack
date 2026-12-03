import asyncio
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import partial
import json
import logging
import os
from pathlib import Path
import stat
import subprocess
import traceback
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from gpustack.api.auth import worker_auth
from gpustack.config.config import Config
from gpustack.schemas.filesystem import (
    MAX_TRAINING_CONFIG_BYTES,
    FileExistsResponse,
    GGUFParseRequest,
    GGUFParseResponse,
)
from gpustack.schemas.models import Model
from gpustack.schemas.post_training_weight_metadata import TrainingWeightMetadata
from gpustack.scheduler.calculator import (
    _gguf_parser_command,
    _gguf_parser_env,
    GPUOffloadEnum,
    calculate_local_model_weight_size,
)

router = APIRouter(dependencies=[Depends(worker_auth)])

logger = logging.getLogger(__name__)

ALLOWED_CONFIG_FILES = {
    "config.json",
    "model_index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "adapter_config.json",
    "preprocessor_config.json",
}


def is_config_file(filename: str) -> bool:
    """Check if a file is a model config file."""
    return filename in ALLOWED_CONFIG_FILES


@contextmanager
def _training_file(directory: str, filename: str):
    mount = os.getenv("GPUSTACK_POST_TRAINING_MODEL_DIR")
    if not mount:
        raise FileNotFoundError
    model = Path(directory)
    if not model.is_absolute() or ".." in model.parts:
        raise ValueError("Invalid model directory")
    root = Path(mount).resolve(strict=True)
    if not model.resolve(strict=True).is_relative_to(root):
        raise ValueError("Model is outside training mount")
    relative = (model / filename).resolve(strict=True).relative_to(root)
    # Pin the resolved directories so concurrent replacements cannot redirect
    # a subsequent open outside the training mount. Hub blob symlinks inside
    # the mount are supported.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        current = os.open(root, flags)
        stack.callback(os.close, current)
        for part in relative.parts[:-1]:
            current = os.open(part, flags, dir_fd=current)
            stack.callback(os.close, current)
        fd = os.open(
            relative.name,
            os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW,
            dir_fd=current,
        )
        stream = stack.enter_context(os.fdopen(fd, "rb"))
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected a regular training model file")
        yield stream, info.st_size


def _read_training_config(directory: str) -> bytes:
    with _training_file(directory, "config.json") as (stream, size):
        if size > MAX_TRAINING_CONFIG_BYTES:
            raise ValueError("Invalid model config")
        body = stream.read(MAX_TRAINING_CONFIG_BYTES + 1)
    if len(body) > MAX_TRAINING_CONFIG_BYTES or not isinstance(json.loads(body), dict):
        raise ValueError("Invalid model config")
    return body


def _read_training_weights(directory: str) -> TrainingWeightMetadata:
    from gpustack_training_estimator.safetensors import inspect_weights

    inventory = inspect_weights(partial(_training_file, directory))
    return TrainingWeightMetadata(source="local_safetensors", **asdict(inventory))


@router.get("/files/training-weight-metadata", response_model=TrainingWeightMetadata)
async def read_training_weight_metadata(directory: str = Query(..., max_length=512)):
    """Summarize only the Safetensors selected by the mounted checkpoint."""
    try:
        return await asyncio.to_thread(_read_training_weights, directory)
    except (ImportError, OSError, ValueError, RuntimeError):
        raise HTTPException(404, detail="Training weight metadata unavailable")


@router.get("/files/training-model-config")
async def read_training_model_config(directory: str = Query(..., max_length=512)):
    """Read only config.json from the Worker's mounted training models."""
    try:
        body = await asyncio.to_thread(_read_training_config, directory)
    except (OSError, ValueError, RuntimeError):
        raise HTTPException(404, detail="Training model configuration unavailable")
    return Response(body, media_type="application/json")


def validate_path_security(path: str, base_path: str = None) -> str:
    """
    Validate path security to prevent directory traversal attacks.

    This function:
    1. Resolves the absolute path (following symlinks)
    2. Validates the path is within the allowed base directory (if provided)
    3. Prevents directory traversal attacks

    Args:
        path: The path to validate
        base_path: Optional base directory that the path must be within

    Returns:
        The validated absolute path

    Raises:
        HTTPException: If the path is invalid or outside the allowed directory

    Security:
    - Uses os.path.realpath to resolve symlinks and get absolute path
    - Validates path is within base_path if provided
    - Prevents directory traversal attacks (../, symlinks, etc.)
    """
    try:
        # Resolve to absolute path, following symlinks
        # This is more secure than os.path.normpath which doesn't resolve symlinks
        resolved_path = os.path.realpath(path)

        # If base_path is provided, ensure the resolved path is within it
        if base_path:
            resolved_base = os.path.realpath(base_path)
            # Use os.path.commonpath to check if resolved_path is under resolved_base
            # This prevents directory traversal attacks
            try:
                common = os.path.commonpath([resolved_base, resolved_path])
                if common != resolved_base:
                    raise HTTPException(
                        status_code=403,
                        detail="Access denied: Path is outside allowed directory",
                    )
            except ValueError:
                # Paths are on different drives (Windows)
                raise HTTPException(
                    status_code=403,
                    detail="Access denied: Path is outside allowed directory",
                )

        return resolved_path

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error validating path {path}: {e}")
        raise HTTPException(status_code=400, detail=f"Invalid path: {str(e)}")


@router.get("/files/model-config")
async def read_model_config(path: str = Query(..., description="File path to read")):
    """
    Read and parse a model config file.
    Only model config files (config.json, model_index.json, etc.) can be read for security.
    Returns the parsed configuration object.

    Security:
    - Uses os.path.realpath to resolve symlinks and prevent directory traversal
    - Only allows reading of whitelisted config files
    - Validates file exists and is a regular file
    """
    try:
        # Validate path security (resolves symlinks, prevents directory traversal)
        validated_path = validate_path_security(path)

        # Check if path exists
        if not os.path.exists(validated_path):
            raise HTTPException(status_code=404, detail=f"File not found: {path}")

        # Check if path is a file
        if not os.path.isfile(validated_path):
            raise HTTPException(status_code=400, detail=f"Path is not a file: {path}")

        # Check if file is a config file for security
        filename = os.path.basename(validated_path)
        if not is_config_file(filename):
            raise HTTPException(
                status_code=403,
                detail="Access denied: Only model config files are allowed to be read",
            )

        # Read and parse JSON file
        try:
            with open(validated_path, "r", encoding="utf-8") as f:
                import json

                config_data = json.load(f)
        except PermissionError:
            raise HTTPException(status_code=403, detail=f"Permission denied: {path}")
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON file: {str(e)}")
        except OSError as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to read file: {str(e)}"
            )

        return config_data

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reading file {path}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to read file: {str(e)}")


@router.get("/files/file-exists", response_model=FileExistsResponse)
async def file_exists(path: str = Query(..., description="Path to check")):
    """
    Check if a path exists.

    Security:
    - Uses os.path.realpath to resolve symlinks and prevent directory traversal
    """
    try:
        # Validate path security (resolves symlinks, prevents directory traversal)
        validated_path = validate_path_security(path)

        # Check if path exists
        exists = os.path.exists(validated_path)
        is_file = os.path.isfile(validated_path) if exists else False
        is_dir = os.path.isdir(validated_path) if exists else False

        return FileExistsResponse(
            exists=exists, path=validated_path, is_file=is_file, is_dir=is_dir
        )

    except Exception as e:
        logger.error(f"Error checking path {path}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to check path: {str(e)}")


def is_diffusion_model(path: str) -> bool:
    """
    Check if a path is a diffusion model by looking for model_index.json file.

    Args:
        path: Directory path to check

    Returns:
        True if model_index.json exists in the directory, False otherwise
    """
    model_index_path = os.path.join(path, "model_index.json")
    try:
        return os.path.isfile(model_index_path)
    except OSError:
        return False


@router.get("/files/model-weight-size")
async def get_model_weight_size(
    path: str = Query(..., description="Directory path to scan"),
):
    """
    Calculate the total size of model weight files in a directory.

    Security:
    - Uses os.path.realpath to resolve symlinks and prevent directory traversal
    - Only scans the specified directory (not recursive for LLM, component dirs for diffusion)
    """
    try:
        # Validate path security (resolves symlinks, prevents directory traversal)
        validated_path = validate_path_security(path)

        if not os.path.exists(validated_path):
            raise HTTPException(status_code=404, detail=f"Directory not found: {path}")

        if not os.path.isdir(validated_path):
            raise HTTPException(
                status_code=400, detail=f"Path is not a directory: {path}"
            )

        is_diffusion = is_diffusion_model(validated_path)

        # Calculate size using utility function
        try:
            total_size = calculate_local_model_weight_size(validated_path, is_diffusion)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except NotADirectoryError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except json.JSONDecodeError as e:
            raise HTTPException(
                status_code=400, detail=f"Invalid model_index.json: {str(e)}"
            )

        return {"size": total_size}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error calculating model weight size for {path}: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to calculate size: {str(e)}"
        )


@router.post("/files/parse-gguf", response_model=GGUFParseResponse)
async def parse_gguf_file(http_request: Request, body: GGUFParseRequest):
    """
    Parse a GGUF file using gguf-parser binary on the worker.

    Security:
    - Uses os.path.realpath to resolve symlinks and prevent directory traversal
    - Only allow parsing of existing files
    - 60 second timeout to prevent long-running processes
    """
    try:
        # 1. Deserialize Model object
        model = Model.model_validate(body.model_dict)

        # 2. Path validation - use validate_path_security for robust security
        validated_path = validate_path_security(model.local_path)

        # Check if file exists
        if not os.path.exists(validated_path):
            raise HTTPException(
                status_code=404, detail=f"File not found: {model.local_path}"
            )

        # Check if path is a file
        if not os.path.isfile(validated_path):
            raise HTTPException(
                status_code=400, detail=f"Path is not a file: {model.local_path}"
            )

        # Update model.local_path to use validated path
        model.local_path = validated_path

        # 3. Build offload enum
        offload_enum = GPUOffloadEnum(body.offload)

        # 4. Prepare kwargs (override parameters)
        kwargs = {}
        if body.tensor_split:
            kwargs["tensor_split"] = body.tensor_split
        if body.rpc:
            kwargs["rpc"] = body.rpc

        # cache_dir from this worker's app.state.config (Worker._serve_apis), not from body.
        worker_cfg: Optional[Config] = getattr(http_request.app.state, "config", None)
        if worker_cfg is not None:
            kwargs["cache_dir"] = worker_cfg.cache_dir

        # 5. Reuse _gguf_parser_command to build command
        command = await _gguf_parser_command(model, offload_enum, **kwargs)
        env = _gguf_parser_env(model)

        # 6. Execute command
        logger.debug(f"Executing gguf-parser command: {' '.join(map(str, command))}")

        # Use subprocess.run in a thread to avoid asyncio event loop issues
        # This is more reliable than asyncio.create_subprocess_exec in worker threads
        def run_command():
            """Run command synchronously in a thread."""
            try:
                result = subprocess.run(
                    command,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=60,
                )
                return result.returncode, result.stdout, result.stderr
            except subprocess.TimeoutExpired:
                return -1, b"", b"Parsing timed out after 60 seconds"

        # Run in thread pool to avoid blocking
        returncode, stdout, stderr = await asyncio.to_thread(run_command)
        logger.debug("Process completed, processing output")

        if returncode == -1:
            # Timeout
            logger.error(f"GGUF parsing timed out for {model.local_path}")
            return GGUFParseResponse(success=False, error=stderr.decode())

        if returncode != 0:
            error_msg = stderr.decode() if stderr else "Unknown error"
            logger.error(f"GGUF parsing failed for {model.local_path}: {error_msg}")
            return GGUFParseResponse(success=False, error=error_msg)

        output_str = stdout.decode()
        logger.debug(f"GGUF parsing succeeded for {model.local_path}")
        return GGUFParseResponse(success=True, output=output_str)

    except HTTPException:
        raise
    except Exception as e:
        error_detail = traceback.format_exc()
        logger.error(f"Error parsing GGUF file: {e}\nTraceback:\n{error_detail}")
        return GGUFParseResponse(success=False, error=f"{type(e).__name__}: {str(e)}")
