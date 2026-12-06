//! The CPU and memory usage of the system and of this process (for the footer), measured once per second on a thread
//! of its own.
//!
//! On Windows, from the kernel's own counters: the CPU time of this process and of the system (`GetProcessTimes`,
//! `GetSystemTimes`) over the exact time between two measurements, the memory load of the system
//! (`GlobalMemoryStatusEx`, as in the Task Manager), and the working set of this process (`GetProcessMemoryInfo`).
//! Elsewhere, sysinfo (refreshing only this process).

use bevy::prelude::*;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const GIB: f64 = (1u64 << 30) as f64;

/// The usage, last measured.
#[derive(Clone, Copy, Default)]
pub struct Usage {
    /// The CPU of the system and of this process, in % of all logical processors.
    pub system_cpu: f64,
    pub process_cpu: f64,
    /// The memory of the system in use (%), and of this process (GiB).
    pub system_memory: f64,
    pub process_memory: f64,
}

/// The latest usage (see `UsagePlugin`).
#[derive(Resource, Clone, Default)]
pub struct LatestUsage(Arc<Mutex<Usage>>);

impl LatestUsage {
    pub fn get(&self) -> Usage {
        self.0.lock().map(|usage| *usage).unwrap_or_default()
    }
}

pub struct UsagePlugin;

impl Plugin for UsagePlugin {
    fn build(&self, app: &mut App) {
        let latest = LatestUsage::default();
        let measured = latest.0.clone();
        std::thread::Builder::new().name("usage".into()).spawn(move || measure_forever(&measured)).expect("a thread for the usage measurements");
        app.insert_resource(latest);
    }
}

// Measures the usage once per second, into `latest`.
fn measure_forever(latest: &Mutex<Usage>) -> ! {
    let mut meter = Meter::new();
    loop {
        std::thread::sleep(Duration::from_secs(1));
        if let Some(usage) = meter.measure()
            && let Ok(mut latest) = latest.lock()
        {
            *latest = usage;
        }
    }
}

#[cfg(windows)]
struct Meter {
    previous: Option<Counters>,
    processors: f64,
}

/// The CPU time counters at one moment (in 100 ns units).
#[cfg(windows)]
#[derive(Clone, Copy)]
struct Counters {
    /// The idle, kernel (with idle) and user time of the system.
    idle: u64,
    kernel: u64,
    user: u64,
    /// The kernel and user time of this process.
    process: u64,
    at: std::time::Instant,
}

#[cfg(windows)]
impl Meter {
    fn new() -> Self {
        let processors = std::thread::available_parallelism().map_or(1, usize::from) as f64;
        Self { previous: None, processors }
    }

    fn measure(&mut self) -> Option<Usage> {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};

        let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut idle, mut kernel, mut user) = (zero, zero, zero);
        let (mut created, mut exited, mut process_kernel, mut process_user) = (zero, zero, zero, zero);
        // SAFETY: the out-pointers are valid for the calls; the pseudo handle of this process needs no closing.
        let (system_ok, process_ok) = unsafe { (GetSystemTimes(&mut idle, &mut kernel, &mut user), GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut process_kernel, &mut process_user)) };
        if system_ok == 0 || process_ok == 0 {
            return None;
        }
        let now = Counters { idle: ticks(idle), kernel: ticks(kernel), user: ticks(user), process: ticks(process_kernel) + ticks(process_user), at: std::time::Instant::now() };
        let before = self.previous.replace(now);

        let mut memory = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..unsafe { std::mem::zeroed() } };
        let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..unsafe { std::mem::zeroed() } };
        // SAFETY: the structures are valid and their sizes set, as the calls require.
        let (memory_ok, counters_ok) = unsafe { (GlobalMemoryStatusEx(&mut memory), GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb)) };

        let before = before?;
        let busy = (now.kernel - before.kernel) - (now.idle - before.idle) + (now.user - before.user);
        let total = (now.kernel - before.kernel) + (now.user - before.user);
        let wall = (now.at - before.at).as_secs_f64() * 1e7;
        Some(Usage { system_cpu: 100. * busy as f64 / (total as f64).max(1.), process_cpu: 100. * (now.process - before.process) as f64 / (wall * self.processors).max(1.), system_memory: if memory_ok != 0 { f64::from(memory.dwMemoryLoad) } else { 0. }, process_memory: if counters_ok != 0 { counters.WorkingSetSize as f64 / GIB } else { 0. } })
    }
}

#[cfg(not(windows))]
struct Meter {
    system: sysinfo::System,
    pid: Option<sysinfo::Pid>,
}

#[cfg(not(windows))]
impl Meter {
    fn new() -> Self {
        Self { system: sysinfo::System::new(), pid: sysinfo::get_current_pid().ok() }
    }

    fn measure(&mut self) -> Option<Usage> {
        use sysinfo::{CpuRefreshKind, MemoryRefreshKind, ProcessRefreshKind, ProcessesToUpdate};
        let pid = self.pid?;
        let system = &mut self.system;
        system.refresh_cpu_specifics(CpuRefreshKind::nothing().with_cpu_usage());
        system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
        system.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), true, ProcessRefreshKind::nothing().with_cpu().with_memory());
        let process = system.process(pid)?;
        Some(Usage { system_cpu: f64::from(system.global_cpu_usage()), process_cpu: f64::from(process.cpu_usage()) / system.cpus().len().max(1) as f64, system_memory: 100. * system.used_memory() as f64 / (system.total_memory() as f64).max(1.), process_memory: process.memory() as f64 / GIB })
    }
}
