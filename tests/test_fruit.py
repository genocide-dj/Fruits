"""Synthetic tests for the pipeline. No real-world accuracy claim."""
import unittest
from collections import Counter

import cv2 as cv
import numpy as np

from src.fruit import detect
from src.fixture import scene, RED, ORANGE, BLUE


def blank():
    return np.full((400,600,3),BLUE,np.uint8)


class FruitTests(unittest.TestCase):
    def test_nine_instances(self):
        rows, _, _ = detect(scene())
        self.assertEqual(Counter(r['label'] for r in rows), {'Apple':5,'Orange':4})
        self.assertEqual(len({r['id'] for r in rows}),9)

    def test_empty(self):
        self.assertEqual(detect(blank())[0], [])

    def test_touching_same_colour(self):
        image = blank()
        for x in [180,318]:
            cv.circle(image,(x,220),70,RED,-1)
        rows = detect(image)[0]
        self.assertEqual([r['label'] for r in rows], ['Apple','Apple'])
        for row,x in zip(sorted(rows,key=lambda r:r['x1']),[180,318]):
            self.assertLess(abs((row['x1']+row['x2'])/2-x),6)

    def test_ambiguous(self):
        image = blank()
        cv.circle(image,(300,200),75,RED,-1)
        cv.ellipse(image,(300,200),(75,75),0,0,180,ORANGE,-1)
        self.assertEqual(detect(image)[0][0]['label'],'Review')

    def test_clipped(self):
        image = blank()
        cv.circle(image,(25,200),65,RED,-1)
        self.assertEqual(detect(image)[0][0]['reason'],'touches image edge')

    def test_nonblue_border(self):
        with self.assertRaises(ValueError):
            detect(np.full_like(blank(),255))

    def test_dimmer_and_different_size(self):
        image = cv.resize(scene(),(1800,1280))
        rows = detect(cv.convertScaleAbs(image,alpha=.55))[0]
        self.assertEqual(Counter(r['label'] for r in rows),{'Apple':5,'Orange':4})
        self.assertGreater(max(r['x2'] for r in rows),1500)

    def test_red_wraparound(self):
        image = blank()
        red = cv.cvtColor(np.uint8([[[177,200,210]]]),cv.COLOR_HSV2BGR)[0,0]
        cv.circle(image,(250,200),65,tuple(map(int,red)),-1)
        self.assertEqual(detect(image)[0][0]['label'],'Apple')
