//! Execution profiling and system monitoring utilities.

use std::collections::HashMap;
use std::fmt;
use std::time::{Duration, Instant};

/// Macro for timing a block of code with a profiler.
///
/// # Examples
/// ```
/// use halcon_core::profiler::Profiler;
/// use halcon_core::profile;
///
/// let mut profiler = Profiler::new();
/// let result = profile!(profiler, "add", 2 + 3);
/// assert_eq!(result, 5);
/// ```
#[macro_export]
macro_rules! profile {
    ($profiler:expr, $name:expr, $body:expr) => {{
        $profiler.time($name, || $body)
    }};
}

/// A simple execution profiler that records durations of named operations.
#[derive(Debug, Clone, Default)]
pub struct Profiler {
    records: HashMap<String, Vec<Duration>>,
}

impl Profiler {
    /// Create a new empty profiler.
    pub fn new() -> Self {
        Self::default()
    }

    /// Time a closure and record the duration under the given name.
    pub fn time<F, R>(&mut self, name: &str, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        let start = Instant::now();
        let result = f();
        let elapsed = start.elapsed();
        self.record(name, elapsed);
        result
    }

    /// Record a duration manually.
    pub fn record(&mut self, name: &str, duration: Duration) {
        self.records
            .entry(name.to_string())
            .or_default()
            .push(duration);
    }

    /// Get statistics for a named operation.
    pub fn stats(&self, name: &str) -> Option<ProfileStats> {
        let durations = self.records.get(name)?;
        if durations.is_empty() {
            return None;
        }

        let count = durations.len();
        let total: Duration = durations.iter().sum();
        let min = *durations.iter().min().unwrap();
        let max = *durations.iter().max().unwrap();
        let mean = total / count as u32;

        Some(ProfileStats {
            count,
            total,
            min,
            max,
            mean,
        })
    }

    /// Get all recorded operation names.
    pub fn operations(&self) -> Vec<&str> {
        self.records.keys().map(|s| s.as_str()).collect()
    }

    /// Clear all records.
    pub fn clear(&mut self) {
        self.records.clear();
    }

    /// Generate a summary report as a formatted string.
    pub fn report(&self) -> String {
        if self.records.is_empty() {
            return "No profiling records.".to_string();
        }

        let mut lines = vec![format!(
            "{:<30} {:>6} {:>12} {:>12} {:>12} {:>12}",
            "Operation", "Count", "Total", "Min", "Max", "Mean"
        )];
        lines.push("-".repeat(90));

        let mut names: Vec<&str> = self.operations();
        names.sort();

        for name in names {
            if let Some(stats) = self.stats(name) {
                lines.push(format!(
                    "{:<30} {:>6} {:>12} {:>12} {:>12} {:>12}",
                    name,
                    stats.count,
                    format_duration(stats.total),
                    format_duration(stats.min),
                    format_duration(stats.max),
                    format_duration(stats.mean),
                ));
            }
        }

        lines.join("\n")
    }
}

/// Statistics for a profiled operation.
#[derive(Debug, Clone)]
pub struct ProfileStats {
    pub count: usize,
    pub total: Duration,
    pub min: Duration,
    pub max: Duration,
    pub mean: Duration,
}

/// Basic system information.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SystemInfo {
    pub cpu_count: usize,
    pub os: String,
    pub arch: String,
}

impl SystemInfo {
    /// Gather current system information.
    pub fn current() -> Self {
        let cpu_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        Self {
            cpu_count,
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
        }
    }
}

impl fmt::Display for SystemInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "OS: {}, Arch: {}, CPUs: {}",
            self.os, self.arch, self.cpu_count
        )
    }
}

fn format_duration(d: Duration) -> String {
    let micros = d.as_micros();
    if micros < 1_000 {
        format!("{} us", micros)
    } else if micros < 1_000_000 {
        format!("{:.2} ms", micros as f64 / 1_000.0)
    } else {
        format!("{:.2} s", d.as_secs_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_time_closure() {
        let mut profiler = Profiler::new();
        let result = profiler.time("add", || 2 + 3);
        assert_eq!(result, 5);

        let stats = profiler.stats("add").unwrap();
        assert_eq!(stats.count, 1);
        assert!(stats.total > Duration::ZERO || stats.total == Duration::ZERO);
    }

    #[test]
    fn test_record_manual() {
        let mut profiler = Profiler::new();
        profiler.record("op1", Duration::from_millis(100));
        profiler.record("op1", Duration::from_millis(200));
        profiler.record("op1", Duration::from_millis(300));

        let stats = profiler.stats("op1").unwrap();
        assert_eq!(stats.count, 3);
        assert_eq!(stats.total, Duration::from_millis(600));
        assert_eq!(stats.min, Duration::from_millis(100));
        assert_eq!(stats.max, Duration::from_millis(300));
        assert_eq!(stats.mean, Duration::from_millis(200));
    }

    #[test]
    fn test_stats_nonexistent() {
        let profiler = Profiler::new();
        assert!(profiler.stats("nope").is_none());
    }

    #[test]
    fn test_operations() {
        let mut profiler = Profiler::new();
        profiler.record("a", Duration::from_millis(10));
        profiler.record("b", Duration::from_millis(20));

        let mut ops = profiler.operations();
        ops.sort();
        assert_eq!(ops, vec!["a", "b"]);
    }

    #[test]
    fn test_clear() {
        let mut profiler = Profiler::new();
        profiler.record("x", Duration::from_millis(10));
        assert_eq!(profiler.operations().len(), 1);

        profiler.clear();
        assert!(profiler.operations().is_empty());
    }

    #[test]
    fn test_report_empty() {
        let profiler = Profiler::new();
        assert_eq!(profiler.report(), "No profiling records.");
    }

    #[test]
    fn test_report_nonempty() {
        let mut profiler = Profiler::new();
        profiler.record("gaussian_blur", Duration::from_millis(50));
        profiler.record("gaussian_blur", Duration::from_millis(60));
        profiler.record("threshold", Duration::from_micros(500));

        let report = profiler.report();
        assert!(report.contains("gaussian_blur"));
        assert!(report.contains("threshold"));
        assert!(report.contains("Count"));
    }

    #[test]
    fn test_profile_macro() {
        let mut profiler = Profiler::new();
        let val = profile!(profiler, "compute", {
            let mut sum = 0u64;
            for i in 0..100 {
                sum += i;
            }
            sum
        });
        assert_eq!(val, 4950);
        assert!(profiler.stats("compute").is_some());
    }

    #[test]
    fn test_system_info() {
        let info = SystemInfo::current();
        assert!(info.cpu_count >= 1);
        assert!(!info.os.is_empty());
        assert!(!info.arch.is_empty());
    }

    #[test]
    fn test_system_info_display() {
        let info = SystemInfo::current();
        let s = format!("{}", info);
        assert!(s.contains("OS:"));
        assert!(s.contains("Arch:"));
        assert!(s.contains("CPUs:"));
    }
}
