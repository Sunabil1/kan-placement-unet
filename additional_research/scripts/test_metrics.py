import unittest
import numpy as np
from binary_metrics import evaluate


class BinaryMetrics(unittest.TestCase):
    def test_empty(self):
        empty = np.zeros((12, 12), bool)
        same = evaluate(empty, empty)
        self.assertEqual((same["iou"], same["nsd_2px"], same["hd95_px"]), (1, 1, None))
        positive = empty.copy()
        positive[4, 4] = True
        for a, b in [(empty, positive), (positive, empty)]:
            pair = evaluate(a, b)
            self.assertEqual((pair["dice"], pair["nsd_2px"], pair["hd95_px"]), (0, 0, None))
        self.assertEqual(evaluate(empty, positive)["normal_false_positive"], 1)

    def test_known_displacement(self):
        a = np.zeros((12, 12), bool)
        b = a.copy()
        a[5, 5], b[5, 7] = True, True
        pair = evaluate(a, b)
        self.assertEqual((pair["hd95_px"], pair["nsd_1px"], pair["nsd_2px"]), (2, 0, 1))
        self.assertEqual(pair["matches"], [])
        same = evaluate(a, a)
        self.assertEqual((same["dice"], same["hd95_px"], same["lesion_tp"]), (1, 0, 1))

    def test_split_lesion(self):
        ref = np.zeros((12, 12), bool)
        pred = ref.copy()
        ref[4, 3:10] = True
        pred[4, 3:7] = pred[4, 8:10] = True
        pair = evaluate(ref, pred)
        self.assertEqual((pair["lesion_tp"], pair["lesion_fp"], pair["lesion_fn"]), (1, 1, 0))


if __name__ == "__main__":
    unittest.main()
