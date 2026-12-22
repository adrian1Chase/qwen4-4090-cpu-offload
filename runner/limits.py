"""Process timeout only. No cloud account operations."""
import time


class Guard:
    def __init__(self,seconds):
        self.end=time.monotonic()+seconds
    def __call__(self):
        left=self.end-time.monotonic()
        if left<=0:
            raise TimeoutError("experiment time limit")
        return left
