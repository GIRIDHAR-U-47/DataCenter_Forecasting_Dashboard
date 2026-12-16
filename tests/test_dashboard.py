"""Exercise the dashboard data contract against the packaged checkpoints."""
import math
import unittest

import pandas as pd
from fastapi import HTTPException

from api import HORIZONS, REG, ROOT, dashboard_sample, dashboard_upload


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = pd.read_csv(ROOT / 'sample_data/sample_336h_input.csv')

    def test_model_and_horizon_coverage(self):
        result = dashboard_sample()
        self.assertEqual(set(result['models']), set(REG['models']))
        self.assertEqual(len(result['forecast_timestamps']), 168)
        self.assertEqual(len(result['telemetry']['sensors']), 16)
        self.assertEqual(result['unit'], 'unverified_source_units')
        for name, item in result['models'].items():
            with self.subTest(model=name):
                self.assertEqual(len(item['forecast']), 168)
                self.assertTrue(all(map(math.isfinite, item['forecast'])))
                for h in HORIZONS:
                    self.assertEqual(item['forecast'][h-1], item['exact_lead_forecast'][str(h)])

    def test_csv_uses_same_history_for_sensors_and_forecasts(self):
        df = self.sample.copy()
        df.loc[df.index[-1], ['total_power', 'pod1_supply_temperature']] = [223.5, 18.5]
        df.loc[df.index[-1], 'pod1_server_chip_temperature'] = float('nan')
        result = dashboard_upload(df.iloc[::-1].to_csv(index=False).encode('utf-8-sig'))
        readings = result['telemetry']
        self.assertEqual(readings['timestamps'][-1], result['history'][-1]['timestamp'])
        self.assertEqual(readings['sensors']['pod1_supply_temperature']['latest'], 18.5)
        self.assertIsNone(readings['sensors']['pod1_server_chip_temperature']['latest'])
        self.assertEqual(readings['missing_sensor_values'], 1)
        self.assertEqual(result['models']['Persistence']['forecast'], [223.5] * 168)
        self.assertEqual(dashboard_sample()['telemetry']['missing_sensor_values'], 0)

    def test_invalid_inputs(self):
        original = self.sample.to_csv(index=False).encode()
        for bad_csv in (
            b'wrong,headers',
            original.replace(b'total_power', b'timestamp', 1),
            self.sample.head(335).to_csv(index=False).encode(),
            self.sample.assign(pod1_server_utilization_fraction=50).to_csv(index=False).encode(),
            self.sample.assign(total_power=-1).to_csv(index=False).encode(),
            self.sample.assign(timestamp='2020-01-17 07:00:00').to_csv(index=False).encode(),
            self.sample.assign(timestamp=self.sample.timestamp + 'Z').to_csv(index=False).encode(),
        ):
            with self.subTest(header=bad_csv[:30]):
                with self.assertRaises(HTTPException) as caught:
                    dashboard_upload(bad_csv)
                self.assertEqual(caught.exception.status_code, 422)
