"""Torch 2.8 GQA split-KV heuristic from flash_attn/flash_api.cpp.

HF decodes each request separately. Four KV heads share 24 query heads.
Keep the single-precision rounding used to choose arithmetic splits.
"""
import math
import struct

MAX_KV_BLOCKS=(8256+63)//64

def split_count(blocks,sm_count=132):
    if not 1<=blocks<=MAX_KV_BLOCKS:raise ValueError('outside fixed8256 capacity')
    f32=lambda v:struct.unpack('f',struct.pack('f',v))[0]
    ceildiv=lambda x,y:(x+y-1)//y
    efficiency=[];max_splits=min(128,sm_count*2,blocks)
    for n in range(1,max_splits+1):
        eligible=n==1 or ceildiv(blocks,n)!=ceildiv(blocks,n-1)
        waves=f32((4*n)/(sm_count*2))
        efficiency.append(f32(waves/math.ceil(waves)) if eligible else 0.)
    threshold=f32(f32(.85)*max(efficiency))
    return next(n for n,v in enumerate(efficiency,1) if v>=threshold)
