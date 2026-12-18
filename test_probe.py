"""Small synthetic checks, independent of weights and audio."""
import unittest
import numpy as np
from sklearn.linear_model import Ridge
from probe import predict,histogram,variants

class ProbeTest(unittest.TestCase):
    def test_histogram(self):
        gram = histogram([[1,2,2],[2,1,2],[100,203]])
        np.testing.assert_allclose(gram,[[1,1,0],[1,1,0],[0,0,1]])
        self.assertEqual(len(list(variants([gram]*8))),26)

    def test_dual(self):
        rng=np.random.default_rng(42)
        X=rng.normal(size=(60,20))
        y=np.arange(60)%3
        train=np.arange(60)<42
        model=Ridge(alpha=1).fit(X[train],np.eye(3)[y[train]])
        pred=predict(X@X.T,y,train,~train)
        np.testing.assert_array_equal(pred,model.predict(X[~train]).argmax(1))

if __name__=='__main__':
    unittest.main()
