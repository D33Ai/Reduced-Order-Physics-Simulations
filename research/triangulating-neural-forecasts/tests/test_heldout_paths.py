import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from extensions.heldout_paths import SIZES, partition, sample


class CompositionalHoldoutTest(unittest.TestCase):
    def test_joint_disjointness_and_component_overlap_by_literal_trajectories(self):
        matrix = partition()[2]
        joints, axes = {}, {}
        for split, n in SIZES.items():
            batch, _, indices = sample(split, matrix)
            path = np.concatenate((batch['history'],batch['future']),axis=1)
            self.assertEqual(len(indices), n)
            self.assertEqual(len(np.unique(indices)), n)
            self.assertTrue(np.all(indices >= 10000))
            joints[split] = set(map(tuple,path.reshape(n,-1)))
            axes[split] = [set(map(tuple,path[:,:,d])) for d in (0,1)]
        self.assertEqual([len(joints[k]) for k in ('train','cal','heldout')],[160,32,64])
        self.assertEqual(len(joints['train'] | joints['cal'] | joints['heldout']),256)
        self.assertEqual(joints['train'],joints['familiar'])
        for s in ('cal','heldout','familiar'):
            self.assertEqual(axes[s],axes['train'])
        self.assertEqual([len(a) for a in axes['train']],[16,16])
