"""
Performance benchmarking utilities for the Tai product search system.
Measures timing and performance metrics before and after search logic modifications.
"""

import time
import statistics
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime
import json

from app.services.product_search import get_product_agent, initialize_product_agent
from app.services.chat_logic import build_chat_response


class PerformanceBenchmark:
    """Performance benchmarking for product search operations."""

    def __init__(self):
        self.results = []
        self.agent = None
        self._ensure_agent_initialized()

    def _ensure_agent_initialized(self):
        """Ensure the product agent is initialized."""
        self.agent = get_product_agent()
        if not self.agent:
            print("Initializing ProductSearchAgent...")
            if initialize_product_agent():
                self.agent = get_product_agent()
                print("✅ ProductSearchAgent initialized successfully")
            else:
                print("❌ Failed to initialize ProductSearchAgent")
                raise RuntimeError(
                    "Cannot run performance tests without ProductSearchAgent"
                )

    def benchmark_search_query(self, query: str, iterations: int = 5) -> Dict[str, Any]:
        """Benchmark a single search query with multiple iterations."""
        if not self.agent:
            raise RuntimeError("ProductSearchAgent not available")

        print(f"🔍 Benchmarking query: {query[:50]}...")

        timings = []
        results = []
        errors = []

        for i in range(iterations):
            try:
                start_time = time.time()

                # Perform the search
                top_id, top_doc, timing_details = self.agent.search(query, top_k=10)

                end_time = time.time()
                total_time = end_time - start_time

                timings.append(total_time)
                results.append(
                    {
                        "iteration": i + 1,
                        "total_time": total_time,
                        "found_result": bool(top_id),
                        "result_id": top_id,
                        "timing_details": timing_details,
                    }
                )

            except Exception as e:
                errors.append(f"Iteration {i+1}: {str(e)}")
                timings.append(None)

        # Calculate statistics
        valid_timings = [t for t in timings if t is not None]

        if valid_timings:
            stats = {
                "min_time": min(valid_timings),
                "max_time": max(valid_timings),
                "avg_time": statistics.mean(valid_timings),
                "median_time": statistics.median(valid_timings),
                "std_dev": (
                    statistics.stdev(valid_timings) if len(valid_timings) > 1 else 0.0
                ),
            }
        else:
            stats = {
                "min_time": 0,
                "max_time": 0,
                "avg_time": 0,
                "median_time": 0,
                "std_dev": 0,
            }

        return {
            "query": query,
            "iterations": iterations,
            "successful_iterations": len(valid_timings),
            "failed_iterations": len(errors),
            "statistics": stats,
            "detailed_results": results,
            "errors": errors,
            "timestamp": datetime.now().isoformat(),
        }

    def benchmark_chat_response(
        self, message: str, iterations: int = 5
    ) -> Dict[str, Any]:
        """Benchmark the full chat response pipeline."""
        print(f"💬 Benchmarking chat response: {message[:50]}...")

        timings = []
        results = []
        errors = []

        for i in range(iterations):
            try:
                start_time = time.time()

                # Build chat response
                messages = [{"type": "text", "content": message}]
                result = build_chat_response("benchmark_chat", messages)

                end_time = time.time()
                total_time = end_time - start_time

                timings.append(total_time)
                results.append(
                    {"iteration": i + 1, "total_time": total_time, "response": result}
                )

            except Exception as e:
                errors.append(f"Iteration {i+1}: {str(e)}")
                timings.append(None)

        # Calculate statistics
        valid_timings = [t for t in timings if t is not None]

        if valid_timings:
            stats = {
                "min_time": min(valid_timings),
                "max_time": max(valid_timings),
                "avg_time": statistics.mean(valid_timings),
                "median_time": statistics.median(valid_timings),
                "std_dev": (
                    statistics.stdev(valid_timings) if len(valid_timings) > 1 else 0.0
                ),
            }
        else:
            stats = {
                "min_time": 0,
                "max_time": 0,
                "avg_time": 0,
                "median_time": 0,
                "std_dev": 0,
            }

        return {
            "message": message,
            "iterations": iterations,
            "successful_iterations": len(valid_timings),
            "failed_iterations": len(errors),
            "statistics": stats,
            "detailed_results": results,
            "errors": errors,
            "timestamp": datetime.now().isoformat(),
        }

    def run_comprehensive_benchmark(self, iterations: int = 3) -> Dict[str, Any]:
        """Run comprehensive performance benchmark on key test cases."""
        print("🚀 Starting Comprehensive Performance Benchmark")
        print("=" * 55)

        benchmark_start = time.time()

        # Test cases from different categories
        test_cases = [
            # Successful products (should remain fast)
            {
                "type": "successful_product",
                "query": 'سلام، لطفاً محصول "مایکروفر بیمکث مدل Steam Cooker ظرف بخار پز Bimax" را برای من پیدا کنید.',
                "expected_result": "amrdye",
            },
            {
                "type": "successful_product",
                "query": "من دنبال خرید تابلو نقاشی هدیه هنری مدل G0231 هستم.",
                "expected_result": "swokwl",
            },
            {
                "type": "successful_product",
                "query": "پرده با طرح چتر و برج ایفل و کد W4838 را می‌خواستم.",
                "expected_result": "igjrwb",
            },
            # Failed products (should improve)
            {
                "type": "failed_product",
                "query": "آیا لوستر اتاق کودک طرح love کد A3891 به طور خاص از چه جنسی ساخته شده است؟",
                "expected_improvement": "Should extract material information",
            },
            {
                "type": "failed_product",
                "query": "می‌خواستم بپرسم اندازه و متراژ فرش طلایی جدید الماس سیلور 1200 شانه چقدر است؟",
                "expected_improvement": "Should extract size information",
            },
            # Type casting issues (numeric responses needed)
            {
                "type": "type_casting",
                "query": "این ست کابینت و روشویی دلفین مدل ZN-R13-W-6040 به همراه آینه و باکس در چند فروشگاه موجود است؟",
                "expected_improvement": "Should return numeric shop count",
            },
            {
                "type": "type_casting",
                "query": "کمترین قیمت برای دستگاه بخور سرد شیائومی مدل F628S ظرفیت ۵ لیتر چقدر است؟",
                "expected_improvement": "Should return numeric price",
            },
            # Control cases
            {"type": "control", "query": "ping", "expected_result": "pong"},
            {
                "type": "control",
                "query": "return base random key: test-123",
                "expected_result": "test-123",
            },
        ]

        benchmark_results = []

        for i, test_case in enumerate(test_cases, 1):
            print(f"\n📊 Running benchmark {i}/{len(test_cases)}: {test_case['type']}")
            print(f"Query: {test_case['query'][:80]}...")

            # Benchmark chat response (full pipeline)
            chat_result = self.benchmark_chat_response(test_case["query"], iterations)
            chat_result.update(
                {
                    "test_type": test_case["type"],
                    "expected_result": test_case.get("expected_result"),
                    "expected_improvement": test_case.get("expected_improvement"),
                }
            )

            # If it's a product search, also benchmark direct search
            if test_case["type"] in ["successful_product", "failed_product"]:
                try:
                    search_result = self.benchmark_search_query(
                        test_case["query"], iterations
                    )
                    chat_result["direct_search_benchmark"] = search_result
                except Exception as e:
                    chat_result["direct_search_error"] = str(e)

            benchmark_results.append(chat_result)

            # Show quick stats
            stats = chat_result["statistics"]
            print(
                f"   ⏱️  Avg time: {stats['avg_time']:.3f}s (±{stats['std_dev']:.3f}s)"
            )
            print(
                f"   ✅ Success rate: {chat_result['successful_iterations']}/{chat_result['iterations']}"
            )

        benchmark_end = time.time()

        # Generate comprehensive report
        total_time = benchmark_end - benchmark_start

        report = {
            "timestamp": datetime.now().isoformat(),
            "total_benchmark_time": total_time,
            "iterations_per_test": iterations,
            "total_tests": len(test_cases),
            "results": benchmark_results,
            "summary": self._calculate_summary_stats(benchmark_results),
        }

        return report

    def _calculate_summary_stats(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate summary statistics across all benchmark results."""
        all_avg_times = [
            r["statistics"]["avg_time"]
            for r in results
            if r["successful_iterations"] > 0
        ]

        if not all_avg_times:
            return {"error": "No successful benchmark runs"}

        # Group by test type
        by_type = {}
        for result in results:
            test_type = result["test_type"]
            if test_type not in by_type:
                by_type[test_type] = []
            by_type[test_type].append(result["statistics"]["avg_time"])

        type_stats = {}
        for test_type, times in by_type.items():
            type_stats[test_type] = {
                "avg_time": statistics.mean(times),
                "min_time": min(times),
                "max_time": max(times),
                "count": len(times),
            }

        return {
            "overall": {
                "avg_time": statistics.mean(all_avg_times),
                "min_time": min(all_avg_times),
                "max_time": max(all_avg_times),
                "std_dev": (
                    statistics.stdev(all_avg_times) if len(all_avg_times) > 1 else 0.0
                ),
            },
            "by_type": type_stats,
            "performance_insights": self._generate_performance_insights(type_stats),
        }

    def _generate_performance_insights(self, type_stats: Dict[str, Dict]) -> List[str]:
        """Generate performance insights based on timing data."""
        insights = []

        # Find fastest and slowest test types
        if len(type_stats) > 1:
            fastest = min(type_stats.items(), key=lambda x: x[1]["avg_time"])
            slowest = max(type_stats.items(), key=lambda x: x[1]["avg_time"])

            insights.append(
                f"Fastest test type: {fastest[0]} ({fastest[1]['avg_time']:.3f}s avg)"
            )
            insights.append(
                f"Slowest test type: {slowest[0]} ({slowest[1]['avg_time']:.3f}s avg)"
            )

            # Performance ratio
            ratio = slowest[1]["avg_time"] / fastest[1]["avg_time"]
            insights.append(
                f"Performance variation: {ratio:.1f}x between fastest and slowest"
            )

        # Control test performance
        if "control" in type_stats:
            control_time = type_stats["control"]["avg_time"]
            insights.append(f"Control test baseline: {control_time:.3f}s")

            # Compare others to control
            for test_type, stats in type_stats.items():
                if test_type != "control":
                    overhead = stats["avg_time"] - control_time
                    insights.append(
                        f"{test_type} overhead: +{overhead:.3f}s vs control"
                    )

        return insights


def save_benchmark_report(
    report: Dict[str, Any], filename: Optional[str] = None
) -> str:
    """Save benchmark report to JSON file."""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"benchmark_report_{timestamp}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"💾 Benchmark report saved to: {filename}")
    return filename


def compare_benchmark_reports(before_file: str, after_file: str):
    """Compare two benchmark reports to show performance changes."""
    with open(before_file, "r", encoding="utf-8") as f:
        before = json.load(f)

    with open(after_file, "r", encoding="utf-8") as f:
        after = json.load(f)

    print("🔍 PERFORMANCE COMPARISON")
    print("=" * 35)

    # Overall performance comparison
    before_overall = before["summary"]["overall"]["avg_time"]
    after_overall = after["summary"]["overall"]["avg_time"]
    change = after_overall - before_overall
    change_pct = (change / before_overall) * 100

    print(f"📈 Overall Performance: {before_overall:.3f}s → {after_overall:.3f}s")
    print(f"📊 Change: {change:+.3f}s ({change_pct:+.1f}%)")

    if change_pct < -5:
        print("🚀 Significant performance improvement!")
    elif change_pct > 5:
        print("⚠️  Performance regression detected")
    else:
        print("➡️  Performance stable")

    # Compare by test type
    print(f"\n📁 PERFORMANCE BY TEST TYPE:")
    for test_type in before["summary"]["by_type"]:
        if test_type in after["summary"]["by_type"]:
            before_time = before["summary"]["by_type"][test_type]["avg_time"]
            after_time = after["summary"]["by_type"][test_type]["avg_time"]
            type_change = after_time - before_time
            type_change_pct = (type_change / before_time) * 100

            print(
                f"   {test_type}: {before_time:.3f}s → {after_time:.3f}s ({type_change_pct:+.1f}%)"
            )


def print_benchmark_summary(report: Dict[str, Any]):
    """Print a human-readable benchmark summary."""
    print("\n" + "=" * 50)
    print("📊 PERFORMANCE BENCHMARK SUMMARY")
    print("=" * 50)

    print(f"⏱️  Total benchmark time: {report['total_benchmark_time']:.2f} seconds")
    print(
        f"🔢 Tests run: {report['total_tests']} (×{report['iterations_per_test']} iterations each)"
    )

    summary = report["summary"]
    overall = summary["overall"]

    print(f"\n🎯 OVERALL PERFORMANCE:")
    print(f"   Average response time: {overall['avg_time']:.3f}s")
    print(f"   Range: {overall['min_time']:.3f}s - {overall['max_time']:.3f}s")
    print(f"   Standard deviation: ±{overall['std_dev']:.3f}s")

    print(f"\n📁 PERFORMANCE BY TEST TYPE:")
    for test_type, stats in summary["by_type"].items():
        print(f"   {test_type}: {stats['avg_time']:.3f}s avg ({stats['count']} tests)")

    print(f"\n💡 PERFORMANCE INSIGHTS:")
    for insight in summary["performance_insights"]:
        print(f"   • {insight}")


if __name__ == "__main__":
    print("Starting performance benchmark...")

    try:
        benchmark = PerformanceBenchmark()
        report = benchmark.run_comprehensive_benchmark(iterations=3)

        # Print summary
        print_benchmark_summary(report)

        # Save report
        report_file = save_benchmark_report(report)

        print(f"\n💡 To compare performance after modifications:")
        print(
            f"   python -c \"from performance_benchmark import compare_benchmark_reports; compare_benchmark_reports('{report_file}', 'new_benchmark.json')\""
        )

    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        print(
            "Make sure your environment is properly configured and Elasticsearch is accessible."
        )
