use serde::Serialize;
use sysinfo::System;

use crate::AppResult;

#[derive(Serialize)]
pub struct SystemInfo {
    pub cpu_usage: f32,
    pub memory_used_mb: u64,
    pub memory_total_mb: u64,
}

#[tauri::command]
pub async fn get_system_info() -> AppResult<SystemInfo> {
    let mut sys = System::new();
    sys.refresh_cpu_usage();
    sys.refresh_memory();

    Ok(SystemInfo {
        cpu_usage: sys.global_cpu_usage(),
        memory_used_mb: sys.used_memory() / 1024 / 1024,
        memory_total_mb: sys.total_memory() / 1024 / 1024,
    })
}
