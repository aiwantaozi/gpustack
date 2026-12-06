"""ms-swift ``--external_plugins`` entry point; see ``runner_plugin``.

ms-swift adds this file's directory to ``sys.path`` before importing it, so the
runner's sibling modules are importable here.
"""

from runner_plugin import install

install()
