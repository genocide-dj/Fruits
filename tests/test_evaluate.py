import unittest
import numpy as np
from evaluate import score, variants


def row(x, label='Apple'):
    return dict(cx=x, cy=100, label=label)


class EvaluationTests(unittest.TestCase):
    truth = [[100,100,'Apple'], [400,100,'Orange']]

    def test_perfect_and_unordered(self):
        result = score(self.truth,[row(401,'Orange'),row(99)],500)
        self.assertTrue(result['exact'])
        self.assertEqual(result['recall'],1)

    def test_duplicate_and_miss_with_correct_total(self):
        result = score(self.truth,[row(100),row(101,'Orange')],500)
        self.assertEqual((result['missed'], result['extra']), (1,1))
        self.assertFalse(result['exact'])

    def test_wrong_label_and_review(self):
        result = score(self.truth,[row(100,'Orange'),row(400,'Review')],500)
        self.assertEqual(result['wrong_or_review'],2)
        self.assertEqual(result['precision'],0)

    def test_no_prediction(self):
        self.assertEqual(score(self.truth,[],500)['missed'],2)

    def test_variant_geometry(self):
        image = np.full((131,201,3),125,np.uint8)
        samples = list(variants(image,True))
        self.assertEqual(len(samples),6)
        self.assertTrue(all(a.shape == image.shape for _, a in samples))