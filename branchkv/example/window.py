"""Collect event counts for a sliding window over ordered timestamps."""

from collections import deque


class Window:
    def __init__(self, seconds):
        self.seconds = seconds
        self.events = deque()

    def push(self, timestamp, kind):
        self.events.append((timestamp, kind))
        self.expire(timestamp)

    def expire(self, now):
        while self.events and self.events[0][0] <= now - self.seconds:
            self.events.popleft()

    def counts(self, now):
        self.expire(now)
        totals = {}
        for _, key in self.events:
            totals[key] = totals.get(key, 0) + 1
        return totals
