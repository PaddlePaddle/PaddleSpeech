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

from paddlespeech.t2s.frontend.normalizer.numbers import normalize_numbers


class TestNormalizeNumbers(unittest.TestCase):
    def test_dollar_cents(self):
        self.assertIn("fifty cents", normalize_numbers("It costs $1.5 today"))
        self.assertIn("five cents", normalize_numbers("It costs $1.05 today"))
        self.assertIn("fifty cents", normalize_numbers("It costs $1.50 today"))


if __name__ == "__main__":
    unittest.main()
