#!/usr/bin/env python3
"""
Main test execution script for the Tai product search system.
Run this script to execute all tests and generate comprehensive reports.
"""
import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tests.test_runner import TestSuite, save_test_report
from tests.performance_benchmark import (
    PerformanceBenchmark,
    save_benchmark_report,
    print_benchmark_summary,
)


def main():
    """Main test execution function."""
    print("🚀 Tai Product Search - Comprehensive Test Suite")
    print("=" * 60)
    print("This will run all tests and performance benchmarks.")
    print("Make sure your environment is properly configured!\n")

    # Check if we should run performance tests
    run_performance = "--no-perf" not in sys.argv
    performance_iterations = 3

    if "--quick" in sys.argv:
        performance_iterations = 1
        print("🏃 Quick mode: Running with minimal iterations")

    try:
        # 1. Run functional tests
        print("🧪 STEP 1: Running Functional Tests")
        print("-" * 40)
        suite = TestSuite()
        test_report = suite.run_all_tests()
        suite.print_summary_report(test_report)

        # Save test report
        test_report_file = save_test_report(test_report)

        # 2. Run performance benchmarks (if requested)
        if run_performance:
            print("\n🏃 STEP 2: Running Performance Benchmarks")
            print("-" * 40)
            try:
                benchmark = PerformanceBenchmark()
                perf_report = benchmark.run_comprehensive_benchmark(
                    iterations=performance_iterations
                )
                print_benchmark_summary(perf_report)

                # Save benchmark report
                perf_report_file = save_benchmark_report(perf_report)

            except Exception as e:
                print(f"⚠️  Performance benchmarks failed: {e}")
                print("This might be due to missing environment configuration.")
                print("Functional tests completed successfully though!")
                perf_report_file = None
        else:
            print("\n⏭️  Skipping performance benchmarks (--no-perf flag)")
            perf_report_file = None

        # 3. Summary and next steps
        print("\n" + "=" * 60)
        print("✅ TEST EXECUTION COMPLETED")
        print("=" * 60)

        print(f"📊 Test Results Summary:")
        summary = test_report["summary"]
        print(f"   • Total Tests: {summary['total_tests']}")
        print(f"   • Passed/Captured: {summary['passed']}")
        print(f"   • Failed: {summary['failed']}")
        print(f"   • Success Rate: {summary['success_rate']:.1f}%")

        print(f"\n📁 Generated Files:")
        print(f"   • Test Report: {test_report_file}")
        if perf_report_file:
            print(f"   • Performance Report: {perf_report_file}")

        print(f"\n🔄 After modifying your search logic:")
        print(f"   1. Run this script again to generate new reports")
        print(f"   2. Compare results using the comparison functions")
        print(f"   3. Focus on improving the failed/type-casting tests")

        # Return success/failure code
        if summary["failed"] > 0:
            print(f"\n⚠️  {summary['failed']} tests are currently failing")
            return 1
        else:
            print(f"\n🎉 All tests passed/captured expected behavior!")
            return 0

    except KeyboardInterrupt:
        print("\n\n⏹️  Test execution interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Test execution failed: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
