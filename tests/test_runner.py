"""
Comprehensive test runner and utilities for the Tai product search system.
Provides readable output formatting and comparison capabilities.
"""

import time
import json
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime

# Import all test modules
from test_successful_products import run_successful_products_tests
from test_failed_products import run_failed_products_tests
from test_type_casting_failures import run_type_casting_tests


class TestResult:
    """Structured test result for better comparison and reporting."""

    def __init__(
        self,
        test_id: str,
        test_name: str,
        status: str,
        execution_time: float,
        result: Dict[str, Any],
        error: Optional[str] = None,
    ):
        self.test_id = test_id
        self.test_name = test_name
        self.status = status
        self.execution_time = execution_time
        self.result = result
        self.error = error
        self.timestamp = datetime.now().isoformat()


class TestSuite:
    """Main test suite runner with comprehensive reporting."""

    def __init__(self):
        self.results = []
        self.start_time = None
        self.end_time = None

    def run_all_tests(self) -> Dict[str, Any]:
        """Run all test categories and return comprehensive results."""
        print("🚀 Starting Tai Product Search Test Suite")
        print("=" * 60)

        self.start_time = time.time()

        # Run successful products tests (must continue to pass)
        print("\n📗 Running Successful Products Tests (Must Continue to Pass)")
        print("-" * 50)
        successful_results = run_successful_products_tests()
        self._process_results(successful_results, "SUCCESSFUL")

        # Run failed products tests (should improve)
        print("\n📙 Running Failed Products Tests (Should Improve)")
        print("-" * 50)
        failed_results = run_failed_products_tests()
        self._process_results(failed_results, "FAILED")

        # Run type casting failure tests (edge cases)
        print("\n📕 Running Type Casting Failure Tests (Edge Cases)")
        print("-" * 50)
        type_casting_results = run_type_casting_tests()
        self._process_results(type_casting_results, "TYPE_CASTING")

        self.end_time = time.time()

        # Generate comprehensive report
        return self._generate_report()

    def _process_results(self, results: List[Dict], category: str):
        """Process and display results for a test category."""
        passed = len(
            [
                r
                for r in results
                if r["status"] in ["PASSED", "CURRENT_BEHAVIOR_CAPTURED"]
            ]
        )
        failed = len([r for r in results if r["status"] == "FAILED"])

        print(f"✅ Passed/Captured: {passed}")
        print(f"❌ Failed: {failed}")
        print(f"📊 Total: {len(results)}")

        # Show failed tests
        if failed > 0:
            print(f"\n❌ Failed Tests in {category}:")
            for result in results:
                if result["status"] == "FAILED":
                    print(f"   - {result['test']}: {result['error']}")

        # Store results with category
        for result in results:
            result["category"] = category
            self.results.append(result)

    def _generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive test report."""
        total_time = self.end_time - self.start_time

        # Categorize results
        successful_tests = [r for r in self.results if r["category"] == "SUCCESSFUL"]
        failed_tests = [r for r in self.results if r["category"] == "FAILED"]
        type_casting_tests = [
            r for r in self.results if r["category"] == "TYPE_CASTING"
        ]

        # Count statuses
        total_passed = len(
            [
                r
                for r in self.results
                if r["status"] in ["PASSED", "CURRENT_BEHAVIOR_CAPTURED"]
            ]
        )
        total_failed = len([r for r in self.results if r["status"] == "FAILED"])

        report = {
            "timestamp": datetime.now().isoformat(),
            "execution_time": total_time,
            "summary": {
                "total_tests": len(self.results),
                "passed": total_passed,
                "failed": total_failed,
                "success_rate": (
                    (total_passed / len(self.results)) * 100 if self.results else 0
                ),
            },
            "categories": {
                "successful_products": {
                    "total": len(successful_tests),
                    "passed": len(
                        [r for r in successful_tests if r["status"] == "PASSED"]
                    ),
                    "failed": len(
                        [r for r in successful_tests if r["status"] == "FAILED"]
                    ),
                    "description": "Tests that must continue to pass after modifications",
                },
                "failed_products": {
                    "total": len(failed_tests),
                    "captured": len(
                        [
                            r
                            for r in failed_tests
                            if r["status"] == "CURRENT_BEHAVIOR_CAPTURED"
                        ]
                    ),
                    "failed": len([r for r in failed_tests if r["status"] == "FAILED"]),
                    "description": "Tests that should improve after search logic enhancements",
                },
                "type_casting_failures": {
                    "total": len(type_casting_tests),
                    "captured": len(
                        [
                            r
                            for r in type_casting_tests
                            if r["status"] == "CURRENT_BEHAVIOR_CAPTURED"
                        ]
                    ),
                    "failed": len(
                        [r for r in type_casting_tests if r["status"] == "FAILED"]
                    ),
                    "description": "Edge cases with numeric/count response requirements",
                },
            },
            "details": self.results,
        }

        return report

    def print_summary_report(self, report: Dict[str, Any]):
        """Print a human-readable summary report."""
        print("\n" + "=" * 60)
        print("📋 TEST SUITE SUMMARY REPORT")
        print("=" * 60)

        print(f"⏱️  Total Execution Time: {report['execution_time']:.2f} seconds")
        print(f"📊 Total Tests: {report['summary']['total_tests']}")
        print(f"✅ Passed/Captured: {report['summary']['passed']}")
        print(f"❌ Failed: {report['summary']['failed']}")
        print(f"📈 Success Rate: {report['summary']['success_rate']:.1f}%")

        print("\n📁 CATEGORY BREAKDOWN:")
        print("-" * 30)

        # Successful products
        successful = report["categories"]["successful_products"]
        print(
            f"📗 Successful Products: {successful['passed']}/{successful['total']} passed"
        )
        print(f"   → These MUST continue working after modifications")

        # Failed products
        failed = report["categories"]["failed_products"]
        print(f"📙 Failed Products: {failed['captured']}/{failed['total']} captured")
        print(f"   → These should IMPROVE after search logic enhancements")

        # Type casting failures
        type_casting = report["categories"]["type_casting_failures"]
        print(
            f"📕 Type Casting Issues: {type_casting['captured']}/{type_casting['total']} captured"
        )
        print(f"   → These need numeric/count response handling")

        print("\n🎯 NEXT STEPS:")
        print("-" * 15)
        print("1. 📗 Ensure successful tests continue passing after modifications")
        print("2. 📙 Focus on improving failed product feature extraction")
        print("3. 📕 Implement shop counting and pricing functionality")
        print("4. 🔄 Re-run tests after search logic changes to compare results")

        if report["summary"]["failed"] > 0:
            print(f"\n⚠️  {report['summary']['failed']} tests are currently failing")
            print("   Check individual test output for debugging information")


def save_test_report(report: Dict[str, Any], filename: Optional[str] = None):
    """Save test report to JSON file for comparison."""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"test_report_{timestamp}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"💾 Test report saved to: {filename}")
    return filename


def compare_test_reports(before_file: str, after_file: str):
    """Compare two test reports to show improvements/regressions."""
    with open(before_file, "r", encoding="utf-8") as f:
        before = json.load(f)

    with open(after_file, "r", encoding="utf-8") as f:
        after = json.load(f)

    print("🔍 TEST REPORT COMPARISON")
    print("=" * 40)

    # Compare success rates
    before_rate = before["summary"]["success_rate"]
    after_rate = after["summary"]["success_rate"]
    rate_change = after_rate - before_rate

    print(
        f"📈 Success Rate Change: {before_rate:.1f}% → {after_rate:.1f}% ({rate_change:+.1f}%)"
    )

    # Compare execution time
    time_before = before["execution_time"]
    time_after = after["execution_time"]
    time_change = time_after - time_before

    print(
        f"⏱️  Execution Time Change: {time_before:.2f}s → {time_after:.2f}s ({time_change:+.2f}s)"
    )

    # Detailed category comparison
    print("\n📁 CATEGORY CHANGES:")
    for category in before["categories"]:
        before_cat = before["categories"][category]
        after_cat = after["categories"][category]

        if "passed" in before_cat:
            before_success = before_cat["passed"]
            after_success = after_cat["passed"]
        else:
            before_success = before_cat["captured"]
            after_success = after_cat["captured"]

        change = after_success - before_success
        print(f"   {category}: {before_success} → {after_success} ({change:+d})")


if __name__ == "__main__":
    # Run the complete test suite
    suite = TestSuite()
    report = suite.run_all_tests()

    # Print summary
    suite.print_summary_report(report)

    # Save report for comparison
    report_file = save_test_report(report)

    print(f"\n💡 To compare results after modifications, run:")
    print(
        f"   python -c \"from test_runner import compare_test_reports; compare_test_reports('{report_file}', 'new_report.json')\""
    )
