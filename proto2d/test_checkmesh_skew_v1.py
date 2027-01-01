"""Run with python3 -m unittest discover -s proto2d -p 'test_checkmesh_skew_v1.py'."""
import unittest

from checkmesh_skew_v1 import skew_faces


class CheckMeshSkew(unittest.TestCase):
    def test_v2512_count_precedes_label(self):
        log = """   *Number of severely non-orthogonal (> 70 degrees) faces: 549.
 ***Max skewness = 4.4457615809269, 10 highly skew faces detected which may impair the quality of the results
  <<Writing 10 skew faces to set skewFaces
Failed 1 mesh checks.
"""
        self.assertEqual(skew_faces(log), 10)

    def test_single_face(self):
        self.assertEqual(skew_faces('Max skewness = 5, 1 highly skew face detected'), 1)

    def test_label_first(self):
        self.assertEqual(skew_faces('Number of highly skew faces: 27'), 27)

    def test_skewness_passes_even_if_another_check_fails(self):
        self.assertEqual(skew_faces('Max skewness = 1.66738197175593 OK.\nFailed 1 mesh checks.'), 0)

    def test_missing_result_is_unknown(self):
        for log in ('', 'checkMesh: command not found', '***Max skewness = 4.45,'):
            with self.subTest(log=log):
                self.assertIsNone(skew_faces(log))


if __name__ == '__main__':
    unittest.main()
