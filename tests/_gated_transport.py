"""A loopback RDMA transport that holds one unit's read until the test releases it (tessera#2748)."""
import threading

from tessera.serving.tier_store import LoopbackRdmaTransport


class GatedTransport(LoopbackRdmaTransport):
    """Holds a read of ``gated`` inside the transport, after its bytes landed in staging, until ``release``."""

    def __init__(self, units, gated):
        super().__init__(units)
        self.gated, self.entered, self.release = gated, threading.Event(), threading.Event()

    def read(self, unit_id, offset, into):
        done = super().read(unit_id, offset, into)
        if unit_id == self.gated:
            self.entered.set()
            assert self.release.wait(30), "test gate never released"
        return done
