"""Deterministic checks of the coupling and the phase readout."""
import unittest
import numpy as np
from sheet import Params, Sheet
from experiment import winding, defects, track


class TestSheet(unittest.TestCase):
    def test_isotropic_kernel_and_dc(self):
        n=24; cx=Sheet(Params(side=n)); a=np.zeros((n,n)); a[0,0]=1
        k=cx.smooth(a,cx.field_filter)
        self.assertAlmostEqual(float(k.sum()),0.,places=10)
        np.testing.assert_allclose(k,k.T,atol=1e-12)
        np.testing.assert_allclose(k[1:,:],k[:0:-1,:],atol=1e-12)
        self.assertGreater(k[0,0],k[0,3])
        self.assertAlmostEqual(Sheet(Params(dc=True)).smooth(a,Sheet(Params(dc=True)).field_filter).sum(),1.)

    def test_no_field_and_seed(self):
        p=Params(side=8,per_site=2,gain=0)
        a=Sheet(p).run(1); b=Sheet(p).run(1)
        self.assertEqual(float(np.abs(a['field']).max()),0)
        np.testing.assert_array_equal(a['activity'],b['activity'])
        self.assertTrue(np.all(np.isfinite(a['activity'])))

    def test_winding(self):
        y,x=np.indices((24,24)); ph=np.arctan2(y-11.5,x-11.5)
        self.assertEqual(abs(int(winding(ph)[11,11])),1)
        self.assertEqual(int(winding(np.zeros_like(ph)).sum()),0)
        plane=np.tile((2*np.pi*np.arange(24)/24)[None,:],(24,1))
        self.assertFalse(winding(plane).any())

    def test_rotating_synthetic_positive_and_plane_negative(self):
        y,x=np.indices((24,24)); t=np.arange(800)*.02
        # Rotating phase on annulus; periodic boundary may generate other
        # candidate singularities, but centre must persist.
        theta=np.arctan2(y-11.5,x-11.5)
        r=.1+.09*np.cos(2*np.pi*t[:,None,None]-theta)
        w,ph,amp=defects(r,.02); q=track(w,ph,amp,.1)
        self.assertGreaterEqual(q['advancing_tracks'],1)
        plane=.1+.09*np.cos(2*np.pi*t[:,None,None]+2*np.pi*x/24)
        w,ph,amp=defects(plane,.02);q=track(w,ph,amp,.1)
        self.assertEqual(q['advancing_tracks'],0)

if __name__=='__main__': unittest.main()
