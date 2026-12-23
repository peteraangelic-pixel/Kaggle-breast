import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import submit_unified as s

class FakeAPI:
    def __init__(self,limits=(1,1),version=1,kernel="COMPLETE",ref=42):
        self.limits=iter(limits)
        self.version,self.kernel,self.ref=version,kernel,ref
        self.pushes,self.submits,self.target=0,0,None
    def competition_get_submission_limits(self,comp):
        v=next(self.limits)
        if isinstance(v,Exception):raise v
        return SimpleNamespace(num_allowed_now=v)
    def kernels_push(self,**kwargs):
        self.pushes+=1
        return SimpleNamespace(version_number=self.version)
    def kernels_status(self,target):
        self.target=target
        return SimpleNamespace(status=self.kernel)
    def competition_submit_code(self,**kwargs):
        self.submits+=1
        assert kwargs["kernel_version"]==self.version
        return SimpleNamespace(ref=self.ref)
    def get_submission(self,ref):
        return SimpleNamespace(status="COMPLETE",public_score=.71)

class Tests(unittest.TestCase):
    def go(self,api):
        with tempfile.TemporaryDirectory() as d:
            return s.submit_once(api,"mock",Path(s.__file__).with_name("day99_unified.ipynb"),d,lambda _:None)
    def test_exact_notebook(self):
        self.assertTrue(s.verify_notebook(Path(s.__file__).with_name("day99_unified.ipynb")))
    def test_no_allowance(self):
        for v in (0,None,RuntimeError("test")):
            api=FakeAPI(limits=(v,))
            with self.assertRaises(RuntimeError):self.go(api)
            self.assertEqual((api.pushes,api.submits),(0,0))
    def test_fail_closed_after_push(self):
        for api in (FakeAPI(version=0),FakeAPI(kernel="ERROR"),FakeAPI(limits=(1,0)),FakeAPI(limits=(1,RuntimeError("test")))):
            with self.assertRaises(RuntimeError):self.go(api)
            self.assertEqual((api.pushes,api.submits),(1,0))
    def test_exact_version_and_single_submit(self):
        api=FakeAPI(version=3)
        self.assertEqual(self.go(api),(42,.71))
        self.assertEqual(api.target,"mock/novartis-day99-unified/3")
        self.assertEqual((api.pushes,api.submits),(1,1))
    def test_ambiguous_submission_not_retried(self):
        api=FakeAPI(ref=0)
        with self.assertRaises(RuntimeError):self.go(api)
        self.assertEqual(api.submits,1)

if __name__=="__main__":unittest.main()
