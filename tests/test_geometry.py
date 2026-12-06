"""Synthetic numerical tests; no biological data are bundled."""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from handoff_common import ridge, fit_scale, orthobasis, geometry

class GeometryTests(unittest.TestCase):
    def test_dual_residual_span_and_gain(self):
        rng=np.random.default_rng(13); X=rng.normal(size=(5,11));Y=rng.normal(size=(5,11));s=fit_scale(X,Y);R=Y-s*X
        c=(rng.normal(size=(1,11))@X.T)@ridge(X,R,0.1)
        _,Q=orthobasis(R)
        np.testing.assert_allclose(c,(c@Q.T)@Q,atol=1e-9)
        e=rng.normal(size=(1,11));pe=(e@Q.T)@Q
        np.testing.assert_allclose(np.sum((e-c)**2),np.sum((e-pe)**2)+np.sum((pe-c)**2),atol=1e-9)
        gain=(np.sum(e*e)-np.sum((e-c)**2))/np.sum(e*e)
        coverage=np.sum(pe*pe)/np.sum(e*e); utilization=1-np.sum((pe-c)**2)/np.sum(pe*pe)
        self.assertAlmostEqual(gain,coverage*utilization)
    def test_bounded_amplitude(self):
        e=np.array([[1.,0.],[0.5,0.]])
        c=np.array([[2.,0.],[1.,0.]])
        g=np.clip(np.sum(e*c)/np.sum(c*c),0,1)
        self.assertAlmostEqual(g,0.5)
        self.assertLess(np.sum((e-g*c)**2),np.sum((e-c)**2))
if __name__=='__main__':unittest.main()
