import contextlib
import io
import unittest
from cli_eval import dispatch


class TestLockedDispatch(unittest.TestCase):
    def setUp(self):
        self.jobs = []
        self.opts = ['--split', 'test', '--locked', '--resume', '--scale', 'test2', '--stage', 'base']

    def enqueue(self, *args):
        self.jobs.append(args)

    def test_single_writer(self):
        dispatch('evaluate', self.opts, self.enqueue)
        self.assertEqual([x[0] for x in self.jobs if x[0] != 'fixed_panel.py'],
                         ['check_rank_cache.py'] * 2 + ['fixed_series.py', 'locked_series.py'])
        self.assertEqual(self.jobs[-1][1], self.opts[-4:])

    def test_reject_before_launch(self):
        for arguments in (['--conditions','closed'], ['--limit','1'], ['--parent','invalid'], ['--stage','missing']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                dispatch('evaluate', self.opts + arguments, self.enqueue)
            self.assertFalse(self.jobs)
