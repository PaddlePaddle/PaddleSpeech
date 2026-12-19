# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import unittest

from paddlespeech.t2s.frontend.zh_normalization.quantifier import RE_TEMPERATURE
from paddlespeech.t2s.frontend.zh_normalization.quantifier import replace_measure
from paddlespeech.t2s.frontend.zh_normalization.quantifier import replace_temperature


class TestQuantifier(unittest.TestCase):
    def test_replace_measure_longer_units_first(self):
        self.assertEqual(replace_measure("5mm"), "5毫米")
        self.assertEqual(replace_measure("5mg"), "5毫克")
        self.assertEqual(replace_measure("5ml"), "5毫升")
        self.assertEqual(replace_measure("5cm"), "5厘米")
        self.assertEqual(replace_measure("5m"), "5米")

    def test_replace_temperature_keeps_celsius_unit(self):
        self.assertEqual(RE_TEMPERATURE.sub(replace_temperature, "3摄氏度"), "三摄氏度")
        self.assertEqual(RE_TEMPERATURE.sub(replace_temperature, "3.5摄氏度"), "三点五摄氏度")
        self.assertEqual(RE_TEMPERATURE.sub(replace_temperature, "-3°C"), "零下三度")


if __name__ == "__main__":
    unittest.main()
