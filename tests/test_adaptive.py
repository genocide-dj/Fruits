import unittest
from unittest.mock import patch
import numpy as np
import cv2 as cv
import adaptive


class AdaptiveTests(unittest.TestCase):
    def test_blank(self):
        self.assertEqual(adaptive.detect(np.zeros((320,640,3),np.uint8)), [])

    def test_missing(self):
        with self.assertRaises(ValueError):
            adaptive.detect(None)

    def test_color_and_duplicate_suppression(self):
        image = np.zeros((320,640,3),np.uint8)
        for x,color in [(100,(0,0,225)),(300,(10,220,100)),(500,(0,135,255))]:
            cv.circle(image,(x,150),65,color,-1)
        proposals = [(0.9,x,150,65) for x in (100,300,500)] + [(0.6,103,150,63)]
        with patch.object(adaptive,'circles',return_value=proposals):
            rows = adaptive.detect(image)
        self.assertEqual([p['label'] for p in rows],['Apple','Apple','Orange'])

    def test_synthetic_scene(self):
        image = np.full((320,640,3),240,np.uint8)
        for x,color in [(120,(0,0,225)),(310,(10,220,100)),(500,(0,135,255))]:
            cv.circle(image,(x,150),65,color,-1,cv.LINE_AA)
        rows = sorted(adaptive.detect(image), key=lambda p:p['cx'])
        self.assertEqual([p['label'] for p in rows],['Apple','Apple','Orange'])
