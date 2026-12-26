"""XPolicyLab entry point: Fast-RUA's PolicyHost with the full-duplex episode instead of its own."""
from rua_harness.runtime import episode
from rua_harness.xpl.adapter import PolicyHost
from XPolicyLab.policy.RuaHarness.model import Model as Base

from pyrualean.skydive.fastrua import dojo


class Model(Base):
    def __init__(self, deploy_cfg):
        super().__init__(deploy_cfg)
        assert isinstance(self.host, PolicyHost)
        episode.play = dojo.play  # PolicyHost imports it when an episode starts
