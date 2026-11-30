# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for comparators.max_all_close_with_accuracy's accuracy metric."""

import numpy as np

from ..utils.comparators import max_all_close_with_accuracy


def test_accuracy_is_a_python_float_for_float32_outputs():
    """The accuracy is recorded as a metric and serialized with json.dumps, which rejects numpy
    scalars; under NumPy 2 the float32 range kept the quotient np.float32."""
    expected = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    actual = expected + np.float32(1e-3)

    result = max_all_close_with_accuracy(actual, expected, rtol=1e-2, atol=1e-5)

    assert result.passed
    assert type(result.accuracy) is float
    assert result.accuracy > 0.0
