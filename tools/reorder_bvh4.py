"""Write a BVH4 copy with breadth-first internal node order."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from cabvh import NODE4, SECTOR, TREE_HEADER, Tree, is_leaf
from validate_bvh4_study import check_hierarchy, require


def reorder_file(source, destination):
    """Change node addresses and internal child references, preserving all other bytes."""
    source, destination = Path(source), Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"{destination}: destination already exists")

    buf = memoryview(source.read_bytes())
    require(len(buf) >= TREE_HEADER.itemsize, source, "missing BVH header")
    header = np.frombuffer(buf, TREE_HEADER, count=1)[0]
    require(header["magic"] == b"CABVHTRE" and header["version"] == 1, source, "expected a v1 BVH file")
    require(header["width"] == 4 and header["nodeBytes"] == NODE4.itemsize, source, "expected a 4-wide tree")
    start = int(header["nodeOffset"])
    count = int(header["nodeCount"])
    end = start + count * NODE4.itemsize
    tri_offset = int(header["triOffset"])
    tri_end = tri_offset + int(header["triSectorCount"]) * SECTOR
    require(TREE_HEADER.itemsize <= start <= end <= tri_offset <= tri_end <= len(buf) and
            start % 128 == 0 and tri_offset % 128 == 0, source, "invalid BVH section offsets")
    nodes = np.frombuffer(buf, NODE4, count=count, offset=start)
    check_hierarchy(Tree(header, nodes, np.frombuffer(buf[tri_offset:tri_end], np.uint8)), source)

    levels = [np.array([0], dtype=np.uint32)]
    children = nodes["child"]
    while True:
        refs = children[levels[-1]].ravel()
        next_level = refs[~is_leaf(refs)]
        if not next_level.size:
            break
        levels.append(next_level)
    order = np.concatenate(levels)
    new_indices = np.empty(count, dtype=np.uint32)
    new_indices[order] = np.arange(count, dtype=np.uint32)

    # Move entire raw records, including the exact float encodings in unused slots.
    records = nodes.view(f"V{NODE4.itemsize}")[order].view(NODE4)
    refs = records["child"]
    internal = ~is_leaf(refs)
    refs[internal] = new_indices[refs[internal]]

    # Publish the complete result atomically without replacing any existing file.
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.") as temporary:
        temporary.write(buf[:start])
        temporary.write(memoryview(records).cast("B"))
        temporary.write(buf[end:])
        temporary.flush()
        os.link(temporary.name, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        reorder_file(args.source, args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
