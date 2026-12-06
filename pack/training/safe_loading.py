"""Refuse remote model code inside the executor process.

ms-swift 4.6.1 hard-codes ``trust_remote_code=True``: the class attribute
``ModelLoader.default_trust_remote_code = True`` in ``swift/model/register.py``
(https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/model/register.py#L160-L161)
and literal ``trust_remote_code=True`` calls in ``swift/model/model_meta.py``,
``swift/pipelines/train/rlhf.py`` and several model-specific loaders. There is
no CLI switch, so a class attribute override alone would miss the literal
calls. The guard therefore works at the Transformers layer every one of those
calls goes through:

* ``resolve_trust_remote_code`` always resolves to False, so a repository
  that needs its own code raises instead of loading it.
* ``get_class_from_dynamic_module`` and ``get_class_in_module``, the only
  functions that import repository Python files, raise.

The ms-swift loader attributes are also set to False so its log messages and
vLLM engine arguments agree with what actually happens.
"""

import importlib
import sys
from typing import Iterable, Optional

_AUTO_MODULES = (
    "transformers.dynamic_module_utils",
    "transformers.models.auto.auto_factory",
    "transformers.models.auto.configuration_auto",
    "transformers.models.auto.tokenization_auto",
    "transformers.models.auto.processing_auto",
    "transformers.models.auto.image_processing_auto",
    "transformers.models.auto.feature_extraction_auto",
    "transformers.models.auto.video_processing_auto",
    "transformers.generation.utils",
)
_BLOCKED_MESSAGE = (
    "Remote model code is disabled in GPUStack training. Use a model whose "
    "architecture is built into Transformers."
)


def _blocked(*args, **kwargs):
    raise ValueError(_BLOCKED_MESSAGE)


def _patch_transformers(module_names: Iterable[str]) -> None:
    dynamic = importlib.import_module("transformers.dynamic_module_utils")
    if getattr(dynamic, "_gpustack_remote_code_blocked", False):
        return
    original_resolve = dynamic.resolve_trust_remote_code
    originals = {
        "get_class_from_dynamic_module": dynamic.get_class_from_dynamic_module,
        "get_class_in_module": dynamic.get_class_in_module,
    }

    def resolve_trust_remote_code(trust_remote_code, *args, **kwargs):
        # Delegating with False keeps Transformers' own error when a
        # repository has no built-in fallback for its custom code.
        original_resolve(False, *args, **kwargs)
        return False

    replacements = {
        "resolve_trust_remote_code": (original_resolve, resolve_trust_remote_code),
        **{name: (func, _blocked) for name, func in originals.items()},
    }
    for name in module_names:
        try:
            importlib.import_module(name)
        except Exception:
            # An optional auto module (for example one that needs torchvision)
            # cannot run remote code if it cannot be imported at all.
            continue
    for name, module in list(sys.modules.items()):
        if not name.startswith("transformers") or module is None:
            continue
        # Only bound names: ``getattr`` on Transformers' lazy modules would
        # import every optional submodule. A lazy name resolved later is
        # read from the already patched ``dynamic_module_utils``.
        namespace = vars(module)
        for attribute, (original, replacement) in replacements.items():
            if namespace.get(attribute) is original:
                setattr(module, attribute, replacement)
    dynamic._gpustack_remote_code_blocked = True


def _patch_swift_loaders(loader_class) -> None:
    pending = [loader_class]
    while pending:
        cls = pending.pop()
        cls.default_trust_remote_code = False
        pending.extend(cls.__subclasses__())


def force_safe_model_loading(
    swift_loader_class: Optional[type] = None,
    transformers_modules: Iterable[str] = _AUTO_MODULES,
) -> None:
    """Install the remote-code guard in the current process.

    Args:
        swift_loader_class: ``swift.model.register.ModelLoader``; looked up
            when omitted. Loader subclasses defined later inherit False unless
            they set the attribute themselves, which the Transformers guard
            still covers.
        transformers_modules: Modules imported before patching so that their
            ``from ... import`` copies of the guarded functions are replaced.
    """
    _patch_transformers(transformers_modules)
    if swift_loader_class is None:
        try:
            from swift.model.register import ModelLoader as swift_loader_class
        except ImportError:
            return
    _patch_swift_loaders(swift_loader_class)
