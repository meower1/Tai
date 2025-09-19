# Tai Product Search - Test Suite

This directory contains comprehensive tests for the Tai product search system, designed to validate functionality before and after search logic modifications.

## Test Categories

### 1. Successful Products Tests (`test_successful_products.py`)

- **Purpose**: Ensure products that currently work (score 1.0) continue working after modifications
- **10 test cases** including sanity checks and product searches
- **Must continue to pass** after any search logic changes

### 2. Failed Products Tests (`test_failed_products.py`)

- **Purpose**: Document current failures that should improve after search enhancements
- **16 test cases** covering feature extraction, status queries, and material information
- **Should improve** after implementing better feature extraction

### 3. Type Casting Failures (`test_type_casting_failures.py`)

- **Purpose**: Handle edge cases requiring numeric responses (counts, prices)
- **12 test cases** covering shop counts, pricing queries, and warranty information
- **Require new functionality** for shop analysis and pricing

### 4. Performance Benchmarks (`performance_benchmark.py`)

- **Purpose**: Measure timing and performance before/after modifications
- **Comprehensive timing analysis** of search operations
- **Compare performance** across different query types

## Quick Start

### Run All Tests

```bash
# From project root
cd tests
python run_tests.py
```

### Run Specific Test Categories

```bash
# Successful products only
python test_successful_products.py

# Failed products only
python test_failed_products.py

# Type casting issues only
python test_type_casting_failures.py

# Performance benchmarks only
python performance_benchmark.py
```

### Options

```bash
# Quick mode (fewer iterations)
python run_tests.py --quick

# Skip performance tests
python run_tests.py --no-perf
```

## Test Results Interpretation

### Before Modifications

- **Successful Products**: All should pass ✅
- **Failed Products**: Document current behavior (not actual failures) 📝
- **Type Casting**: Show current limitations 📝

### After Modifications

- **Successful Products**: Must still pass ✅
- **Failed Products**: Should show improvements 📈
- **Type Casting**: May improve with new functionality 📈

## Report Comparison

After modifying search logic, compare results:

```python
from test_runner import compare_test_reports
compare_test_reports('test_report_before.json', 'test_report_after.json')

from performance_benchmark import compare_benchmark_reports
compare_benchmark_reports('benchmark_before.json', 'benchmark_after.json')
```

## Key Test Cases

### Working Examples (Must Continue Working)

- `ping` → `{"message": "pong"}`
- Microwave search → `base_random_keys: ["amrdye"]`
- Curtain with code W4838 → `base_random_keys: ["igjrwb"]`

### Improvement Targets

- Material queries: "از چه جنسی ساخته شده است؟"
- Size queries: "اندازه چقدر است؟"
- Status queries: "نو است یا دست دوم؟"

### New Functionality Needed

- Shop counting: "چند فروشگاه موجود است؟"
- Pricing: "کمترین قیمت چقدر است؟"
- Geographic pricing: "قیمت در شهر قم"

## Environment Requirements

Tests require:

- Elasticsearch connection (for performance benchmarks)
- OpenAI API access (for search functionality)
- All app dependencies installed

For Docker environment:

```bash
docker compose exec api python tests/run_tests.py
```

## Files Generated

- `test_report_YYYYMMDD_HHMMSS.json` - Functional test results
- `benchmark_report_YYYYMMDD_HHMMSS.json` - Performance metrics
- Console output with detailed results and next steps
