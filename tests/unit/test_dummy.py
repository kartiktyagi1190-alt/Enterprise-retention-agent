# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Unit tests for the customer retention agent logic.
"""

from app.agent import lookup_customer_data


def test_lookup_customer_data_vip() -> None:
    """Verifies that a VIP customer profile is looked up correctly."""
    data = lookup_customer_data("VIP-123")
    assert data.get("tier") == "VIP"
    assert data.get("name") == "Alice Smith"


def test_lookup_customer_data_standard() -> None:
    """Verifies that a Standard customer profile is looked up correctly."""
    data = lookup_customer_data("STD-456")
    assert data.get("tier") == "Standard"
    assert data.get("name") == "Bob Jones"


def test_lookup_customer_data_nonexistent() -> None:
    """Verifies that looking up a nonexistent customer ID returns an empty dict."""
    data = lookup_customer_data("NONEXISTENT")
    assert data == {}
