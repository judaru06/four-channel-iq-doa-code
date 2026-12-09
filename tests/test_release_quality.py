"""Verify saved quality outputs and path adaptation without IQ or FFT processing."""
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QUALITY = ROOT / "reference_results" / "quality"


def entrypoint():
    spec = importlib.util.spec_from_file_location("quality_entrypoint", ROOT / "src/dataset_quality.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SavedQualityTests(unittest.TestCase):
    def test_frozen_files(self):
        hashes = json.loads((ROOT / "provenance/quality_sha256.json").read_text())
        for relative, expected in hashes.items():
            with self.subTest(file=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected)

    def test_inventory_and_missing_dc(self):
        q = pd.read_csv(QUALITY / "metricas_calidad_oscar_3800.csv", float_precision="round_trip")
        self.assertEqual(len(q), 3800)
        self.assertEqual(q.acquisition_id.nunique(), 950)
        self.assertFalse(q.duplicated(["acquisition_id", "channel"]).any())
        self.assertTrue(q.groupby("acquisition_id").channel.apply(lambda x: set(x) == {0, 1, 2, 3}).all())
        self.assertEqual(q.groupby("geometry").size().to_dict(), {"COPRIME": 1456, "NESTED": 1356, "ULA": 988})
        for field in ["rx_dc_offset_dbc", "rx_dc_offset_dbfs"]:
            missing = q[q[field].isna()]
            self.assertEqual(len(missing), 68)
            self.assertEqual(set(missing.geometry), {"COPRIME"})
            self.assertEqual(missing.acquisition_id.nunique(), 17)
        self.assertTrue(np.isfinite(q[["snr_db", "freq_offset_hz"]]).all().all())
        splits = pd.read_csv(ROOT / "splits/final_assignments.csv")
        self.assertEqual(set(q.acquisition_id), set(splits.acquisition_id))

    def test_saved_powers(self):
        q = pd.read_csv(QUALITY / "metricas_calidad_oscar_3800.csv", float_precision="round_trip")
        s = pd.read_csv(QUALITY / "sensibilidad_snr_actualizada.csv", float_precision="round_trip")
        self.assertEqual(len(s), 15200)
        self.assertEqual(set(s.bins), {3, 5, 11, 501})
        self.assertFalse(s.duplicated(["geometry", "filename", "bins"]).any())
        self.assertTrue(s.groupby(["geometry", "filename"]).size().eq(4).all())
        np.testing.assert_allclose(s.power_raw - s.power_noise_subtracted, s.power_subtracted, rtol=0, atol=1e-17)
        np.testing.assert_allclose(s.power_subtracted, s.bins * s.noise_bin_mean_estimate, rtol=0, atol=1e-20)
        joined = s[s.bins.eq(501)].merge(q, on=["geometry", "filename", "acquisition_id", "channel"], validate="one_to_one")
        self.assertEqual(len(joined), 3800)
        np.testing.assert_array_equal(joined.power_raw, joined.tone_raw_power)
        np.testing.assert_array_equal(joined.power_noise_subtracted, joined.tone_corrected_power)

    def test_table3_from_saved_metrics(self):
        q = pd.read_csv(QUALITY / "metricas_calidad_oscar_3800.csv", float_precision="round_trip")
        q["timestamp"] = pd.to_datetime(q.timestamp)
        actual = entrypoint().load_original().build_table3_summary(q).set_index("array_type")
        expected = pd.read_csv(QUALITY / "tabla3_verificada.csv", float_precision="round_trip").set_index("array_type")
        actual = actual.loc[expected.index, expected.columns]
        np.testing.assert_allclose(actual.to_numpy(dtype=float), expected.to_numpy(dtype=float), rtol=0, atol=1e-10)

    def test_adapter_changes_paths_only(self):
        wrapper = entrypoint()
        original = wrapper.load_original()
        configs = [dict(x) for x in original.ARRAY_CONFIGS]
        constants = {k: getattr(original, k) for k in ["FS", "TONE_FREQ", "TONE_GUARD_BINS", "DC_GUARD_BINS", "TONE_SEARCH_HZ", "MAX_ABS_SAMPLE"]}
        scientific = original.build_report
        wrapper.configure(original, Path("DATA"), Path("results/new_quality"))
        self.assertIs(original.build_report, scientific)
        self.assertEqual(constants, {k: getattr(original, k) for k in constants})
        for before, after in zip(configs, original.ARRAY_CONFIGS):
            self.assertEqual({k: v for k, v in before.items() if k != "folder"}, {k: v for k, v in after.items() if k != "folder"})
            self.assertEqual(after["folder"], Path("DATA") / before["folder"].parent.name / "IQ_samps")


if __name__ == "__main__":
    unittest.main()
