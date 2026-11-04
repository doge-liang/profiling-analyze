"""Inclusive interval containment preserving all overlapping candidates."""
from bisect import bisect_right


class ContainmentIndex:
    def __init__(self, records):
        self.records = sorted(records, key=lambda r: r[0])
        self.starts = [r[0] for r in self.records]
        self.max_ends = []
        end = -1
        for _, right, _ in self.records:
            end = max(end, right)
            self.max_ends.append(end)

    def containing(self, left, right):
        pos = bisect_right(self.starts, left)-1
        found = []
        while pos >= 0 and self.max_ends[pos] >= right:
            a, b, payload = self.records[pos]
            if a <= left and right <= b:
                found.append(payload)
            pos -= 1
        return list(reversed(found))
