#!/usr/bin/env python3
"""
Simple test runner that can be used inside Docker container.
Usage: docker compose exec api python run_tests.py
"""

import sys
import importlib.util
import traceback

def run_test_file(test_file_path):
    """Run a specific test file."""
    print(f"Loading test file: {test_file_path}")
    
    spec = importlib.util.spec_from_file_location("test_module", test_file_path)
    test_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test_module)
    
    # Find the test class
    test_class = None
    for attr_name in dir(test_module):
        attr = getattr(test_module, attr_name)
        if (isinstance(attr, type) and 
            attr_name.startswith('Test') and 
            hasattr(attr, '__dict__')):
            test_class = attr
            break
    
    if not test_class:
        print("No test class found!")
        return False
    
    # Run the tests
    test_instance = test_class()
    test_methods = [name for name in dir(test_instance) if name.startswith('test_')]
    
    passed = 0
    failed = 0
    failed_tests = []
    
    print(f"\nRunning {len(test_methods)} tests from {test_class.__name__}...")
    
    for test_method_name in test_methods:
        try:
            test_method = getattr(test_instance, test_method_name)
            test_method()
            print(f"✅ {test_method_name}")
            passed += 1
        except Exception as e:
            print(f"❌ {test_method_name}: {str(e)}")
            failed += 1
            failed_tests.append((test_method_name, str(e)))
    
    print(f"\n{'='*60}")
    print(f"TEST RESULTS")
    print(f"{'='*60}")
    print(f"PASSED: {passed}/{len(test_methods)}")
    print(f"FAILED: {failed}/{len(test_methods)}")
    
    if failed_tests:
        print(f"\nFAILED TESTS:")
        for test_name, error in failed_tests:
            print(f"  - {test_name}: {error}")
    
    return failed == 0

def main():
    if len(sys.argv) != 2:
        print("Usage: python run_tests.py <test_file_path>")
        print("Example: python run_tests.py tests/test_successful_products.py")
        sys.exit(1)
    
    test_file = sys.argv[1]
    success = run_test_file(test_file)
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()