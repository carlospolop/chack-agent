import subprocess
import sys

import chack_agent


def test_light_submodule_import_does_not_load_the_agent() -> None:
    code = (
        "import sys, chack_agent.model_aliases\n"
        "assert 'chack_agent.agent' not in sys.modules\n"
        "assert 'chack_agent.llm_gateway' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_package_exports_resolve_on_first_use() -> None:
    from chack_agent.agent import Chack
    from chack_agent.config import load_config

    assert chack_agent.Chack is Chack
    assert chack_agent.load_config is load_config
    assert all(hasattr(chack_agent, name) for name in chack_agent.__all__)
