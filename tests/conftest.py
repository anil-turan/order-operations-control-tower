import pandas as pd
import pytest

from control_tower.generator import generate, write_dataset
from control_tower.pipeline import load_inputs, run


@pytest.fixture
def products():
    return pd.DataFrame({
        "product_code": ["TIS-101", "TIS-102", "KTR-101"],
        "description": ["Toilet tissue A", "Toilet tissue B", "Kitchen roll A"],
        "family": ["Toilet tissue", "Toilet tissue", "Kitchen roll"],
        "case_per_pallet": [40, 50, 20],
    })


def sales_row(**kw):
    row = {"order_no": "14001", "customer": "Ashby Foods Ltd", "product_code": "TIS-101",
           "cases": "40", "case_per_pallet": "40", "pallets": "1.0", "unit_price": "5.0",
           "total": "200.0", "customer_ref": "PO1", "status": "Open",
           "order_date": "2025-11-03", "delivery_date": "2025-11-07", "rep": "R. Kaur"}
    row.update({k: str(v) for k, v in kw.items()})
    return row


@pytest.fixture
def make_sales():
    def _make(*rows):
        return pd.DataFrame([sales_row(**r) for r in rows])
    return _make


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    write_dataset(generate(), d)
    return d


@pytest.fixture(scope="session")
def result(dataset_dir):
    return run(load_inputs(dataset_dir))
