"""Index arithmetic for a complete binary tree stored level by level.

Inner nodes are numbered 0 .. 2^depth - 2 with the root at 0; node i has
children 2i + 1 (left) and 2i + 2 (right). Leaves are numbered separately from
left to right.
"""


class Topology:
    def __init__(self, depth):
        self.depth = depth
        self.n_inner = 2 ** depth - 1
        self.n_leaves = 2 ** depth

    def level(self, d):
        """Slice of the inner nodes at depth d (root has depth 0)."""
        if not 0 <= d < self.depth:
            raise IndexError("no inner nodes at that depth")
        return slice(2 ** d - 1, 2 ** (d + 1) - 1)

    def levels(self):
        for d in range(self.depth):
            yield d, self.level(d)

    def left(self, node):
        return 2 * node + 1

    def right(self, node):
        return 2 * node + 2

    def depth_of(self, node):
        return (node + 1).bit_length() - 1
