"""Fixed two-CTA history partition, including the current token."""
# After 66 history blocks, accumulate several blocks per arithmetic split.
# Cap each split at 4096 tokens. At the capacity boundary the final split
# holds one block. Both persistent partition CTAs still receive similar work.
SHORT_BLOCK_LIMIT = 66
MAX_BLOCKS_PER_SPLIT = 64
MAX_KV_BLOCKS = 129

def split_width(blocks):
    if not 1 <= blocks <= MAX_KV_BLOCKS:
        raise ValueError("context exceeds the fixed attention capacity")
    return 1 if blocks <= SHORT_BLOCK_LIMIT else min(MAX_BLOCKS_PER_SPLIT, (blocks + 1) // 2)

def split_count(blocks):
    width = split_width(blocks)
    return (blocks + width - 1) // width
