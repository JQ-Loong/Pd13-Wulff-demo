import tempfile
import unittest
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from PIL import Image

import pd13_wulff_demo as demo


class Pd13WulffDemoTests(unittest.TestCase):
    def test_surface_family_counts(self):
        self.assertEqual(Counter(demo.NORMAL_FAMILIES), {"111": 8, "100": 6, "110": 12})
        np.testing.assert_allclose(np.linalg.norm(demo.NORMALS, axis=1), 1.0)

    def test_default_wulff_envelope_excludes_110_facets(self):
        _vertices, _simplices, families = demo.wulff_polyhedron(2.5)
        self.assertIn("111", families)
        self.assertIn("100", families)
        self.assertNotIn("110", families)

    def test_fcc_threshold_selects_exactly_13_atoms(self):
        parent = demo.make_parent_lattice()
        metrics = demo.wulff_metric(demo.dimensionless_positions(parent))
        threshold = demo.threshold_for_atom_count(metrics, 13)
        self.assertEqual(int(np.count_nonzero(metrics <= threshold + 1e-9)), 13)

    def test_ase_default_returns_pd13(self):
        atoms, source, actual = demo.build_pd13()
        self.assertEqual(actual, 13)
        self.assertEqual(len(atoms), 13)
        self.assertIn("实际 13", source)

    def test_short_gif_can_be_written(self):
        visual = demo.Pd13WulffDemo()
        visual.timeline = [(0, 0.0), (1, 0.0), (2, 0.0), (3, 1.0)]
        visual.animation = demo.FuncAnimation(
            visual.figure,
            visual.render_timeline,
            frames=range(len(visual.timeline)),
            interval=80,
            repeat=False,
            blit=False,
            cache_frame_data=False,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "smoke.gif"
            visual.save_gif(destination, fps=4)
            self.assertGreater(destination.stat().st_size, 1_000)
            with Image.open(destination) as image:
                self.assertGreaterEqual(image.n_frames, 4)


if __name__ == "__main__":
    unittest.main()
