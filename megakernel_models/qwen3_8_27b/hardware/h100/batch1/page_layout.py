"""Geometry shared by the weight packer, both loaders, and consumer warps.

Page numbers in this module are logical within one VM instruction. The VM maps
each logical page through the worker's FIFO handoff before touching shared RAM.
"""
PAGE_BYTES = 10 * 1024
PAGE_ELEMENTS = PAGE_BYTES // 2
K_BANK = 1024
TILE_ROWS = 32
MMA_K = 16


def page_shape(width):
    """Rows per page and pages per 32-row bank at this BF16 contraction width."""
    rows = PAGE_ELEMENTS // width
    return rows, (TILE_ROWS + rows - 1) // rows


FULL_ROWS, FULL_PAGES = page_shape(K_BANK)
ROWS_768, PAGES_768 = page_shape(768)
ROWS_512, PAGES_512 = page_shape(512)
LAST_FULL_PAGE = FULL_PAGES - 1
LAST_ROWS = TILE_ROWS - LAST_FULL_PAGE * FULL_ROWS
ACTIVATION_OFFSET = LAST_ROWS * K_BANK
ACTIVATION_CAPACITY = PAGE_ELEMENTS - ACTIVATION_OFFSET
WEIGHT_END = 2 * FULL_PAGES
HALF_ROWS = TILE_ROWS // 2
FULL_PAGES_PER_HALF = HALF_ROWS // FULL_ROWS
PAGES_PER_HALF = FULL_PAGES_PER_HALF + 1

# The two short UpGate groups occupy disjoint regions of one page. Each Down
# activation spans two aligned page suffixes and must cover its widest stripe.
assert 2 * (HALF_ROWS % FULL_ROWS) <= FULL_ROWS
assert ACTIVATION_CAPACITY % K_BANK == 0 and 2 * ACTIVATION_CAPACITY >= 5888

# Each region uses one split-K geometry for a consecutive range of 32-row tiles.
ATTENTION_OUTPUT_REGIONS = ((4, 0, 8), (2, 8, 48), (1, 48, 160))
LINEAR_OUTPUT_REGIONS = ((8, 0, 2), (4, 2, 8), (2, 8, 60), (1, 60, 160))
