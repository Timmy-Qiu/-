from pathlib import Path
import tempfile
import fcntl
import unittest
from card_order import candidates

class CardOrder(unittest.TestCase):
    def test_eligibility_and_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            rows=['GPU-0, 61439, 0','GPU-1, 61440, 1','GPU-2, 65536, 20','GPU-3, 66536, 20','GPU-4, N/A, 0']
            self.assertEqual(candidates(rows,folder),['GPU-1','GPU-3','GPU-2'])
            for kind in ('card','secondary'):
                with (folder/f'{kind}-GPU-1.lock').open('w') as f:
                    fcntl.flock(f,fcntl.LOCK_EX)
                    self.assertEqual(candidates(rows,folder),['GPU-3','GPU-2','GPU-1'])
            self.assertEqual(candidates(rows[:1],folder),[])
