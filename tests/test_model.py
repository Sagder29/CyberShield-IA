import unittest
import numpy as np
from src import model
from src.features import extract, hostname

class TestCore(unittest.TestCase):
    def test_features(self):
        self.assertEqual(hostname('https://example.com/a'), 'example.com')
        self.assertEqual(len(extract('https://example.com/a')), 9)
    def test_sigmoid(self):
        np.testing.assert_allclose(model.sigmoid(np.array([0., 1.])), [0.5, 0.7310585786])
    def test_desk(self):
        X=np.array([[0.],[2.]])
        y=np.array([0.,1.]); w=np.array([0.]); b=0.
        self.assertAlmostEqual(model.loss(X,y,w,b), np.log(2))
        dw,db=model.gradients(X,y,w,b)
        np.testing.assert_allclose(dw,[-.5]); self.assertAlmostEqual(db,0.)
        w,b,h=model.train(X,y,lr=.1,epochs=1)
        np.testing.assert_allclose(w,[.05]); self.assertAlmostEqual(b,0.)
    def test_gradient_numerical(self):
        X=np.array([[1.,2.],[-1.,.5],[.3,-.8]])
        y=np.array([1.,0.,1.]); w=np.array([.2,-.3]); b=.1; eps=1e-5
        dw,db=model.gradients(X,y,w,b)
        num=[]
        for j in range(len(w)):
            d=np.zeros_like(w); d[j]=eps
            num.append((model.loss(X,y,w+d,b)-model.loss(X,y,w-d,b))/(2*eps))
        nb=(model.loss(X,y,w,b+eps)-model.loss(X,y,w,b-eps))/(2*eps)
        print('Gradiente analítico:',dw,db,'numérico:',num,nb)
        np.testing.assert_allclose(dw,num,atol=1e-6,rtol=1e-5)
        np.testing.assert_allclose(db,nb,atol=1e-6,rtol=1e-5)
    def test_f1(self):
        self.assertAlmostEqual(model.f1_score_own(np.array([1,1,0,0]),np.array([1,0,1,0])),.5)
        self.assertEqual(model.f1_score_own(np.zeros(2),np.zeros(2)),0.)
    def test_prediction(self):
        np.testing.assert_array_equal(model.predict(np.array([[-1.],[1.]]),np.array([1.]),0.),[0,1])

if __name__=='__main__': unittest.main()
