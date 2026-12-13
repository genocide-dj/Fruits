import unittest
import cv2 as cv
import numpy as np
from segment import detect, analyze, debug_view
from src.preprocessing import prepare
from src.segmentation import masks


class SegmentationTests(unittest.TestCase):
    def scene(self):
        photo = np.full((320,640,3),245,np.uint8)
        for x in (200,320):
            cv.circle(photo,(x,160),65,(0,125,255),-1)
        cv.circle(photo,(500,160),55,(30,180,80),-1)
        return photo

    def test_invalid(self):
        with self.assertRaises(ValueError):
            prepare(None)

    def test_mask(self):
        _, hsv, light, _ = prepare(self.scene())
        a,b = masks(hsv, light)
        self.assertTrue(a[160,200] and b[160,500])
        self.assertEqual(int(a[0,0]),0)

    def test_touching(self):
        rows = sorted(detect(self.scene(),'watershed'),key=lambda row:row['cx'])
        self.assertEqual([r['label'] for r in rows],['Orange','Orange','Apple'])
        self.assertEqual(len({r['marker'] for r in rows}),3)

    def test_scale(self):
        big = cv.resize(self.scene(), (1280,640))
        xs = sorted(r['cx'] for r in detect(big))
        np.testing.assert_allclose(xs,[400,640,1000],atol=25)

    def test_blank(self):
        self.assertEqual(detect(np.zeros_like(self.scene())),[])

    def test_stages(self):
        photo = self.scene()
        rows,_,markers,distance,fg,_ = analyze(photo)
        self.assertEqual(markers.shape,fg.shape)
        self.assertGreater(distance.max(),0)
        self.assertEqual(debug_view(photo,rows,'watershed').shape,(716,1280,3))
