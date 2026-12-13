import unittest
import cv2 as cv
import numpy as np
import benchmark
import edge
import segment


class EdgeTests(unittest.TestCase):
    def test_peak(self):
        self.assertGreater(benchmark.peak_mib(), 0)

    def test_divisor(self):
        for size, div in [(640,1),(1279,1),(1280,2),(2560,4)]:
            self.assertEqual(benchmark.divisor('smart',(size,500)),div)

    def test_mapping(self):
        rows = [dict(cx=20,cy=10,radius=8,label='Apple')]
        result = edge.restore(rows,(600,1200),(300,600))
        self.assertEqual(result[0],dict(cx=40,cy=20,radius=16,label='Apple'))
        self.assertEqual(rows[0]['cx'],20)

    def test_bad_decode(self):
        with self.assertRaises(ValueError):
            edge.decode(b'',1)

    def test_jpeg_size(self):
        data = cv.imencode('.jpg',np.zeros((480,640,3),np.uint8))[1].tobytes()
        self.assertEqual(edge.decode(data,4).shape,(120,160,3))

    def test_equivalence(self):
        photo = np.full((600,1200,3),245,np.uint8)
        for x in (300,590):
            cv.circle(photo,(x,300),140,(0,125,255),-1)
        rows = edge.detect(photo)
        self.assertTrue(rows)
        self.assertEqual(rows,segment.detect(photo))


    def test_compact_divisor(self):
        self.assertEqual(benchmark.divisor('compact',(3456,2592)),4)

    def test_compact_coordinates(self):
        from src.compact import detect
        photo = np.full((480,800,3),245,np.uint8)
        cv.circle(photo,(400,240),95,(0,125,255),-1)
        rows = detect(photo)
        self.assertTrue(any(abs(p['cx']-400)<20 and abs(p['cy']-240)<20 for p in rows))


if __name__ == '__main__':
    unittest.main()
