"""Prove that the executor guard stops repository code from running.

The child processes use the real Transformers loader against a local model
whose ``auto_map`` points at a ``configuration_x.py`` that writes a marker file
when imported. With the guard installed the marker must never appear, even
though the caller explicitly passes ``trust_remote_code=True`` as ms-swift does.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None,
    reason="Requires Transformers",
)

PACK = Path(__file__).resolve().parent

CHILD = """
import json, sys
sys.path.insert(0, sys.argv[1])
model, guarded = sys.argv[2], sys.argv[3] == "1"
report = {}
if guarded:
    from safe_loading import force_safe_model_loading

    class ModelLoader:
        default_trust_remote_code = True

    class QwenLoader(ModelLoader):
        pass

    class CustomLoader(QwenLoader):
        default_trust_remote_code = True

    force_safe_model_loading(ModelLoader)
    report["loaders"] = [
        cls.default_trust_remote_code
        for cls in (ModelLoader, QwenLoader, CustomLoader)
    ]
from transformers import AutoConfig
from transformers.dynamic_module_utils import resolve_trust_remote_code

try:
    config = AutoConfig.from_pretrained(model, trust_remote_code=True)
    report["loaded"] = type(config).__name__
except Exception as error:
    report["error"] = type(error).__name__ + ": " + str(error)
report["resolved"] = resolve_trust_remote_code(True, model, True, True)
print(json.dumps(report))
"""


@pytest.fixture
def remote_model(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    marker = tmp_path / "remote-code-ran"
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gpustack-remote",
                "auto_map": {"AutoConfig": "configuration_x.XConfig"},
            }
        )
    )
    (model / "configuration_x.py").write_text(
        "from pathlib import Path\n"
        "from transformers import PretrainedConfig\n"
        f"Path({str(marker)!r}).write_text('ran')\n"
        "class XConfig(PretrainedConfig):\n"
        "    model_type = 'gpustack-remote'\n"
    )
    return model, marker


def run_child(tmp_path, model, guarded):
    scripts = tmp_path / "scripts"
    scripts.mkdir(exist_ok=True)
    script = scripts / "child.py"
    script.write_text(CHILD)
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf"),
        "HF_MODULES_CACHE": str(tmp_path / "modules"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_VERBOSITY": "error",
    }
    result = subprocess.run(
        [sys.executable, "-I", str(script), str(PACK), str(model), guarded],
        cwd=scripts,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_guard_blocks_remote_code_despite_trust_remote_code_true(
    tmp_path, remote_model
):
    model, marker = remote_model
    report = run_child(tmp_path, model, "1")
    assert "loaded" not in report
    assert "error" in report
    assert report["resolved"] is False
    assert not marker.exists()
    # ms-swift's ModelLoader and every subclass default to False, including
    # one that sets the attribute itself.
    assert report["loaders"] == [False, False, False]


def test_without_guard_the_fixture_runs_its_code(tmp_path, remote_model):
    """The fixture is a real remote-code model, so the guarded test is meaningful."""
    model, marker = remote_model
    report = run_child(tmp_path, model, "0")
    assert report.get("loaded") == "XConfig", report
    assert marker.read_text() == "ran"


def test_guard_replaces_dynamic_imports(tmp_path, remote_model):
    model, marker = remote_model
    script = tmp_path / "direct.py"
    script.write_text(
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from safe_loading import force_safe_model_loading\n"
        "force_safe_model_loading(type('L', (), {}))\n"
        "force_safe_model_loading(type('L', (), {}))\n"
        "from transformers.dynamic_module_utils import get_class_from_dynamic_module\n"
        "try:\n"
        "    get_class_from_dynamic_module('configuration_x.XConfig', sys.argv[2])\n"
        "except ValueError as error:\n"
        "    print(error)\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", str(script), str(PACK), str(model)],
        cwd=tmp_path,
        env={**os.environ, "HF_MODULES_CACHE": str(tmp_path / "modules")},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "Remote model code is disabled" in result.stdout
    assert not marker.exists()
