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

"""TensorDescriptor reads whether pre-quantized data is swizzled or in the logical layout from its shapes.

Swizzled data [K // 4, F * 4] carries dense scales [K // 32, F]; logical data carries scales blocked
along K in place ([F, K // 32] for [F, K] data, [K // 32, F] for [K, F] data). No shape fits two.
"""

from types import SimpleNamespace

import pytest
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import (
    QuantScheme,
    TensorDescriptor,
    TensorOrientation,
)

# (K, F): square, K = 4F and F = 4K are the shapes where swizzled and logical data coincide.
SHAPES = [(512, 512), (2048, 512), (512, 2048), (5120, 2560), (64, 128)]
ORIENTATIONS = [TensorOrientation.F_BY_K, TensorOrientation.K_BY_F]


def _tensor(shape):
    return SimpleNamespace(shape=shape, dtype="float8_e4m3fn")


def _swizzled(K, F):
    return _tensor((K // 4, F * 4)), _tensor((K // 32, F))


def _logical(K, F, orientation):
    if orientation == TensorOrientation.K_BY_F:
        return _tensor((K, F)), _tensor((K // 32, F))
    return _tensor((F, K)), _tensor((F, K // 32))


def _descriptor(data, scales, orientation=None, quant_scheme=QuantScheme._1x32):
    return TensorDescriptor(data=data, scales=scales, orientation=orientation, quant_scheme=quant_scheme)


@pytest.mark.parametrize("K, F", SHAPES)
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_logical_layout_is_detected(K, F, orientation):
    td = _descriptor(*_logical(K, F, orientation))
    assert td.is_prequant_logical_layout
    assert td.orientation == orientation
    assert td.logical_shape == (K, F)


@pytest.mark.parametrize("K, F", SHAPES)
def test_swizzled_is_not_logical(K, F):
    td = _descriptor(*_swizzled(K, F))
    assert not td.is_prequant_logical_layout
    assert td.logical_shape == (K, F)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_conflicting_orientation_is_rejected(orientation):
    other = TensorOrientation.K_BY_F if orientation == TensorOrientation.F_BY_K else TensorOrientation.F_BY_K
    with pytest.raises(AssertionError, match="Kernel validation exception"):
        _descriptor(*_logical(2048, 512, orientation), orientation=other)


def test_logical_layout_is_1x32_only():
    with pytest.raises(AssertionError, match="1x32 only"):
        _descriptor(*_logical(2048, 512, TensorOrientation.F_BY_K), quant_scheme=QuantScheme.WRAPX)


def test_scales_matching_no_layout_are_rejected():
    with pytest.raises(AssertionError, match="Kernel validation exception"):
        _descriptor(_tensor((512, 2048)), _tensor((32, 512)))
