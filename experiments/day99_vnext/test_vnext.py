"""Synthetic correctness checks; no Kaggle information."""
import unittest
import numpy as np
from horizon_rank import censor_weights
from novartis import native

class TestVNext(unittest.TestCase):
    def test_censoring_weights(self):
        t=np.array([100,200,300,400])
        e=np.array([1,0,1,0])
        valid,y,w=censor_weights(t,e,300)
        np.testing.assert_array_equal(valid,[True,False,True,True])
        np.testing.assert_array_equal(y,[1,0,1,0])
        np.testing.assert_allclose(w[valid],[1,1.5,1.5])
    def test_pairs_orientation(self):
        t=np.array([100.,200.,200.,300.]);e=np.array([1.,1.,0.,0.])
        self.assertTrue(native.available())
        i,j=native.build_pairs(t,e)
        self.assertEqual(set(zip(i,j)),{(0,1),(0,2),(0,3),(1,2),(1,3)})
        scores=native.harrell_c_many(t,e,np.array([[4.,3.,2.,1.],[1.,2.,3.,4.]]))
        np.testing.assert_allclose(scores,[1.,0.])
if __name__=="__main__":unittest.main()
