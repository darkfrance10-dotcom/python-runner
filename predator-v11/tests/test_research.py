import unittest
from predator.research import fit_exponential_hawkes, CUSUMDetector, ProbabilityMonitor, RegimeClassifier

class ResearchTests(unittest.TestCase):
    def test_hawkes_requires_sufficient_data_and_fits(self):
        self.assertIsNone(fit_exponential_hawkes([1,2,3]))
        times=[]; t=0.0
        for gap in [0.2,0.1,0.3,0.15,0.4]*12:
            t+=gap; times.append(t)
        fit=fit_exponential_hawkes(times)
        self.assertIsNotNone(fit); self.assertGreater(fit.mu,0)
        self.assertLess(fit.branching_ratio,1)
    def test_cusum_detects_shift(self):
        c=CUSUMDetector(drift=.2,threshold=2)
        hits=[c.update(1.0) for _ in range(5)]
        self.assertIn('UPSHIFT',hits)
    def test_probability_monitor(self):
        m=ProbabilityMonitor();m.add(.9,1);m.add(.8,0)
        self.assertAlmostEqual(m.brier,.325)
        self.assertEqual(sum(x['count'] for x in m.calibration()),2)
    def test_regime_warmup(self):
        r=RegimeClassifier()
        self.assertEqual(r.update(101,100),'WARMUP')

if __name__=='__main__': unittest.main()
