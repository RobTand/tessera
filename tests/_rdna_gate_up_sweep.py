"""Dense gate/up batch sizes for the Split-K order-invariance tests, and the host plan that prices them."""

# Split-K plans fall to one slice only once the batch fills the grid: 20-WGP gfx1151 needs M = 1024, 32-WGP gfx1201 128..256.
GATE_UP_BATCHES = (2, 16, 64, 128, 256, 512, 1024)
